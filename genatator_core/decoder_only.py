"""Causal label decoding with cross-attention to the known DNA sequence."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import TokenClassifierOutput
from transformers.models.t5gemma.modeling_t5gemma import rotate_half

from .gpt_head import DynamicCache, EncoderDecoderCache, SlidingWindowCache, T5GemmaSegmentationHead


def multi_offset_loss(logits, targets):
    """Average valid offsets within each transcript, then average transcripts."""
    k = logits.size(2)
    future = F.pad(targets, (0, k - 1), value=-100).unfold(1, k, 1)
    errors = F.cross_entropy(logits.flatten(0, 2).float(), future.reshape(-1), reduction="none")
    sums = errors.view_as(future).sum((1, 2))
    return (sums / future.ne(-100).sum((1, 2))).mean()


class DNACrossAttention(nn.Module):
    """Use T5Gemma's own projections with RoPE aligned to nucleotide coordinates."""

    def __init__(self, attention):
        super().__init__()
        self.q_proj, self.k_proj = attention.q_proj, attention.k_proj
        self.v_proj, self.o_proj = attention.v_proj, attention.o_proj
        self.head_dim = attention.head_dim
        self.scaling = attention.scaling
        self.dropout = attention.attention_dropout

    def _heads(self, x):
        return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

    def forward(self, hidden_states, encoder_hidden_states, *, dna_rope, dna_lengths,
                position=0, dna_cache=None, dna_start=0, **kwargs):
        cos, sin = dna_rope

        def rotate(x, start):
            span = slice(start, start + x.size(2))
            return x * cos[:, None, span].to(x.dtype) + rotate_half(x) * sin[:, None, span].to(x.dtype)

        query = rotate(self._heads(self.q_proj(hidden_states)), position)
        if dna_cache is not None and self in dna_cache:
            key, value = dna_cache[self]
        else:
            key = rotate(self._heads(self.k_proj(encoder_hidden_states)), 0)
            value = self._heads(self.v_proj(encoder_hidden_states))
            if dna_cache is not None:
                dna_cache[self] = key, value

        # Slice each transcript before attention. This excludes N padding and
        # keeps fused SDPA available without creating a dense 32k x 64k mask.
        attended = []
        for i, end in enumerate(dna_lengths):
            attended.append(F.scaled_dot_product_attention(
                query[i:i+1], key[i:i+1, :, dna_start:end], value[i:i+1, :, dna_start:end],
                dropout_p=self.dropout if self.training else 0.0, scale=self.scaling,
            ))
        return self.o_proj(torch.cat(attended).transpose(1, 2).flatten(2)), None


class DecoderOnlySegmentation(nn.Module):
    """Input i combines DNA[i] and label[i-1]. Offset zero predicts label[i]."""

    def __init__(self, *, context_size, decoder_hidden_size, decoder_intermediate_size,
                 num_decoder_layers, num_attention_heads, num_key_value_heads,
                 dropout_rate, attention_dropout, multi_token_prediction, encoder_lookahead):
        super().__init__()
        width = decoder_hidden_size
        if width % (2 * num_attention_heads) or num_attention_heads != num_key_value_heads:
            raise ValueError("Use equal Q/KV head counts and even RoPE head dimensions")
        if encoder_lookahead < 0:
            raise ValueError("DNA lookahead must be nonnegative")
        self.context_size = context_size
        self.cross_attention_span = context_size + encoder_lookahead
        self.nucleotide_embedding = nn.Embedding(5, width)
        self.label_embedding = nn.Embedding(2, width)
        self.decoder = T5GemmaSegmentationHead._build_t5gemma_decoder(
            hidden_size=width, intermediate_size=decoder_intermediate_size,
            num_layers=num_decoder_layers, num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads, context_size=context_size,
            dropout_rate=dropout_rate, attention_dropout=attention_dropout, compact_vocab=True,
        )
        for layer in self.decoder.layers:
            layer.cross_attn = DNACrossAttention(layer.cross_attn)
        self.classifier = nn.Linear(width, 2 * multi_token_prediction)
        self.loss_fn = multi_offset_loss

    def _rope(self, dna):
        positions = torch.arange(dna.size(1), device=dna.device)[None]
        return self.decoder.rotary_emb(dna, positions)

    def forward(self, input_ids, letter_level_labels, letter_level_labels_mask,
                autoregressive=False, dna_lengths=None, **kwargs):
        if autoregressive:
            return TokenClassifierOutput(logits=self.generate(input_ids))
        valid = letter_level_labels_mask.bool()
        length = valid.size(1)
        if length > self.context_size or not length <= input_ids.size(1) <= self.cross_attention_span:
            raise ValueError("Invalid decoder target or DNA span")
        if dna_lengths is None:
            if input_ids.size(1) == length:
                dna_lengths = valid.sum(1).tolist()
            elif len(input_ids) == 1:
                dna_lengths = (input_ids.size(1),)
            else:
                raise ValueError("Provide dna_lengths for batches with DNA lookahead")
        if len(dna_lengths) != len(input_ids) or any(n < 1 or n > input_ids.size(1) for n in dna_lengths):
            raise ValueError("Invalid DNA memory lengths")
        labels = T5GemmaSegmentationHead._categorical_targets(letter_level_labels, valid)
        # Give all CUDA projections the same minimum extent. Memory slices
        # and the causal target mask exclude the extra positions.
        extent = max(length, min(self.context_size, 4096)) if input_ids.is_cuda else length
        if input_ids.size(1) < extent:
            input_ids = F.pad(input_ids, (0, extent - input_ids.size(1)), value=4)
        dna = self.nucleotide_embedding(input_ids)
        bos = self.decoder.embed_tokens.weight[self.decoder.config.bos_token_id]
        history = torch.cat((bos.expand(len(dna), 1, -1), self.label_embedding(labels[:, :-1])), dim=1)
        if length < extent:
            history = F.pad(history, (0, 0, 0, extent - length))
        inputs = dna[:, :extent] + history
        hidden = self.decoder(
            inputs_embeds=inputs, attention_mask={"sliding_attention": None},
            encoder_hidden_states=dna, encoder_attention_mask={"full_attention": None},
            dna_rope=self._rope(dna),
            dna_lengths=dna_lengths, use_cache=False,
        ).last_hidden_state
        logits = self.classifier(hidden)[:, :length].contiguous().unflatten(-1, (-1, 2))
        return TokenClassifierOutput(
            loss=self.loss_fn(logits, labels.masked_fill(~valid, -100)),
            logits=T5GemmaSegmentationHead._five_track_compatibility_logits(logits[:, :, 0]),
        )

    @torch.no_grad()
    def generate(self, input_ids, **kwargs):
        """Decode one unpadded transcript with the same moving DNA window as the GPT head."""
        if input_ids.size(0) != 1 or not input_ids.size(1):
            raise ValueError("Generation requires one nonempty transcript")
        dna = self.nucleotide_embedding(input_ids)
        rope = self._rope(dna)
        dna_cache = {}
        cache = EncoderDecoderCache(SlidingWindowCache(
            config=self.decoder.config, max_batch_size=1, max_cache_len=self.context_size,
            device=dna.device, dtype=dna.dtype,
        ), DynamicCache())
        previous = self.decoder.embed_tokens.weight[self.decoder.config.bos_token_id]
        steps = []
        for t in range(dna.size(1)):
            start = min(max(0, t + 1 - self.context_size), max(0, dna.size(1) - self.cross_attention_span))
            end = min(dna.size(1), start + self.cross_attention_span)
            result = self.decoder(
                inputs_embeds=dna[:, t:t+1] + previous,
                attention_mask=T5GemmaSegmentationHead._bounded_generation_self_attention_mask(
                    filled_length=t+1, cache_length=self.context_size, device=dna.device, dtype=dna.dtype,
                ),
                encoder_hidden_states=dna, encoder_attention_mask={"full_attention": None},
                dna_rope=rope, dna_lengths=(end,), position=t, dna_cache=dna_cache, dna_start=start,
                past_key_values=cache, use_cache=True, cache_position=torch.tensor([t], device=dna.device),
            )
            cache = result.past_key_values
            logits = F.linear(result.last_hidden_state, self.classifier.weight[:2], self.classifier.bias[:2])
            steps.append(logits)
            previous = self.label_embedding(logits.argmax(-1))
        return T5GemmaSegmentationHead._five_track_compatibility_logits(torch.cat(steps, dim=1))
