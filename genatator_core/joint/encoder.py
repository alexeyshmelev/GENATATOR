"""B1 ModernGENA encoder and the repository's nucleotide expansion."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from torch import nn
from transformers.models.modernbert.modeling_modernbert import apply_rotary_unpadded

from genatator_core.amt_models import AMTTokenClassifier
from genatator_core.backbones import HiddenStateBackbone


@contextmanager
def _continuous_flash_positions(encoder, start):
    """Keep ModernBERT's native Flash Attention and offset its rotary table."""
    with ExitStack() as stack:
        for layer in encoder.layers:
            rotary = layer.attn.rotary_emb

            def with_offset(qkv, cu_seqlens, max_seqlen=None, *, source=rotary):
                width = int(max_seqlen)
                source._update_cos_sin_cache(start + width, device=qkv.device, dtype=qkv.dtype)
                return apply_rotary_unpadded(
                    qkv, source._cos_cached[start:start + width], source._sin_cached[start:start + width],
                    cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                )

            stack.enter_context(patch.object(rotary, "forward", with_offset))
        yield


class JointEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.limit = int(config["encoder_context"])
        self.kind = config.get("encoder", "plain")
        backbone = config["backbone_path"]
        trust = config.get("trust_remote_code", True)
        allow_legacy = config.get("allow_unsafe_torch_load_with_torch_lt_2_6", False)
        if self.kind == "plain":
            self.backbone = HiddenStateBackbone(backbone, "moderngena", trust, allow_unsafe_torch_load=allow_legacy)
            model_config = self.backbone.config
            if model_config.model_type != "modernbert" or getattr(model_config, "rope_scaling", None):
                raise ValueError("Joint plain context extension requires native ModernBERT rotary positions")
            model_config.max_position_embeddings = self.limit
        elif self.kind == "amt":
            params = dict(config["amt"])
            memory_tokens = params["num_mem_tokens"]
            segment_positions = params["segment_size"] + memory_tokens
            if segment_positions > 8192:
                raise ValueError("A joint ModernGENA segment supports up to 8,192 positions including memory")
            repo = params.pop("amt_repo_id")
            self.backbone = AMTTokenClassifier(
                backbone, "moderngena", 5, trust_remote_code=trust, amt_repo_id=repo,
                allow_unsafe_torch_load=allow_legacy, encoder_only=True, **params,
            )
            if segment_positions > self.backbone.encoder_config.max_position_embeddings:
                self.backbone.encoder_config.max_position_embeddings = segment_positions
        else:
            raise ValueError(f"Unsupported joint encoder {self.kind!r}")
        self.hidden_size = self.backbone.hidden_size

    def forward(self, input_ids, attention_mask, token_type_ids=None, *, position_ids=None):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape != attention_mask.shape:
            raise ValueError("Joint ModernGENA requires one sample with aligned IDs and attention mask")
        if input_ids.shape[1] > self.limit:
            raise ValueError(f"Encoder input has {input_ids.shape[1]} positions, above the {self.limit}-position limit")
        if self.kind == "amt":
            return self.backbone.encode_hidden(input_ids=input_ids, attention_mask=attention_mask)
        if position_ids is not None:
            encoder = self.backbone._encoder()
            with ExitStack() as stack:
                start = int(position_ids[0, 0])
                # The native Flash Attention path ignores position_ids and
                # always starts its rotary cache at zero.
                if start and encoder.config._attn_implementation == "flash_attention_2":
                    stack.enter_context(_continuous_flash_positions(encoder, start))
                return encoder(
                    input_ids=input_ids, attention_mask=attention_mask,
                    position_ids=position_ids, return_dict=True,
                ).last_hidden_state
        # One native attention call per sample. Do not use the chunking adapter.
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
