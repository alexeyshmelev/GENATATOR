"""Causal DNA segmentation with a T5Gemma decoder and no sequence encoder."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import TokenClassifierOutput

from .gpt_head import T5GemmaSegmentationHead


def multi_offset_loss(logits, targets):
    """Average valid offsets within each transcript, then average transcripts."""
    k = logits.size(2)
    future = F.pad(targets, (0, k - 1), value=-100).unfold(1, k, 1)
    errors = F.cross_entropy(logits.flatten(0, 2).float(), future.reshape(-1), reduction="none")
    sums = errors.view_as(future).sum((1, 2))
    return (sums / future.ne(-100).sum((1, 2))).mean()


class DecoderOnlySegmentation(nn.Module):
    """Input i combines DNA[i] and label[i-1]. Offset zero predicts label[i]."""

    def __init__(self, *, context_size, decoder_hidden_size, decoder_intermediate_size,
                 num_decoder_layers, num_attention_heads, num_key_value_heads,
                 dropout_rate, attention_dropout, multi_token_prediction):
        super().__init__()
        width = decoder_hidden_size
        if width % (2 * num_attention_heads) or num_attention_heads != num_key_value_heads:
            raise ValueError("Use equal Q/KV head counts and even RoPE head dimensions")
        self.context_size = context_size
        self.nucleotide_embedding = nn.Embedding(5, width)
        self.label_embedding = nn.Embedding(2, width)
        self.decoder = T5GemmaSegmentationHead._build_t5gemma_decoder(
            hidden_size=width, intermediate_size=decoder_intermediate_size,
            num_layers=num_decoder_layers, num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads, context_size=context_size,
            dropout_rate=dropout_rate, attention_dropout=attention_dropout, compact_vocab=True,
        )
        # One zero memory vector gives a zero residual with bias-free K/V/O.
        # Keep the entire cross-attention block in checkpoints for later reuse.
        for layer in self.decoder.layers:
            layer.cross_attn.requires_grad_(False)
            layer.pre_cross_attn_layernorm.requires_grad_(False)
            layer.post_cross_attn_layernorm.requires_grad_(False)
        self.classifier = nn.Linear(width, 2 * multi_token_prediction)
        self.loss_fn = multi_offset_loss

    def _decode(self, ids, previous, *, cache=None, generate=False):
        bases = self.nucleotide_embedding(ids)
        if cache is None:
            bos = self.decoder.embed_tokens.weight[self.decoder.config.bos_token_id]
            previous = torch.cat((bos.expand(len(ids), 1, -1), previous), dim=1)
        return self.decoder(
            inputs_embeds=bases + previous,
            # Sequences are right padded. Causal SDPA cannot see later padding.
            attention_mask={"sliding_attention": None},
            encoder_hidden_states=bases.new_zeros(len(ids), 1, bases.size(-1)),
            encoder_attention_mask={"full_attention": None},
            past_key_values=cache, use_cache=generate,
        )

    def forward(self, input_ids, letter_level_labels, letter_level_labels_mask,
                autoregressive=False, **kwargs):
        if autoregressive:
            return TokenClassifierOutput(logits=self.generate(input_ids))
        valid = letter_level_labels_mask.bool()
        if input_ids.size(1) > self.context_size:
            raise ValueError("Decoder input exceeds configured context")
        labels = T5GemmaSegmentationHead._categorical_targets(letter_level_labels, valid)
        # Very short CUDA sequences can switch BF16 reduction order with
        # batch size. Use a common minimum extent, then discard right padding.
        length = input_ids.size(1)
        pad = max(0, min(self.context_size, 4096) - length) if input_ids.is_cuda else 0
        if pad:
            input_ids = F.pad(input_ids, (0, pad), value=4)
        history = F.pad(labels, (0, pad)) if pad else labels
        hidden = self._decode(input_ids, self.label_embedding(history[:, :-1])).last_hidden_state
        logits = self.classifier(hidden)[:, :length].contiguous().unflatten(-1, (-1, 2))
        return TokenClassifierOutput(
            loss=self.loss_fn(logits, labels.masked_fill(~valid, -100)),
            logits=T5GemmaSegmentationHead._five_track_compatibility_logits(logits[:, :, 0]),
        )

    @torch.no_grad()
    def generate(self, input_ids, **kwargs):
        """Free generation uses only DNA and the model's first-offset predictions."""
        cache = None
        previous = self.label_embedding.weight.new_empty(len(input_ids), 0, self.label_embedding.embedding_dim)
        steps = []
        for base in input_ids.split(1, dim=1):
            result = self._decode(base, previous, cache=cache, generate=True)
            cache = result.past_key_values
            logits = F.linear(result.last_hidden_state, self.classifier.weight[:2], self.classifier.bias[:2])
            steps.append(logits)
            previous = self.label_embedding(logits.argmax(-1))
        return T5GemmaSegmentationHead._five_track_compatibility_logits(torch.cat(steps, dim=1))
