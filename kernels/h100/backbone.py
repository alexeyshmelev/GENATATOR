"""Instance-local ModernBERT mask generation and dense-input FP32 window tiling."""

import ctypes
from contextvars import ContextVar
from functools import lru_cache
from types import MethodType

import torch
import torch.nn.functional as F

from .band_grad import LocalVJP
from .native import library
from .pointwise import install_mlp, rotary
from .split_forward import LocalForward

dense_capture = ContextVar("genatator_h100_dense_capture", default=None)


@lru_cache(maxsize=1)
def _window_kernel():
    call = library("window.cu").h100_masks
    call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
    call.restype = ctypes.c_int
    return call


def _masks(encoder, mask):
    length = mask.size(1)
    if not mask.is_cuda or encoder.dtype != torch.float32 or mask.size(0) != 1 or not 0 < length <= 32768:
        return encoder._h100_native_update_attention_mask(mask, output_attentions=False)
    current = mask.float().contiguous()
    shape = (1, 1, length, length)
    global_mask = current.new_empty(shape)
    local_mask = current.new_empty(shape)
    with torch.cuda.device(mask.device):
        status = _window_kernel()(
            current.data_ptr(),
            global_mask.data_ptr(),
            local_mask.data_ptr(),
            length,
            encoder.config.local_attention // 2,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"H100 window mask launch failed with CUDA status {status}")
    if (
        encoder.training
        and length >= 2048
        and torch.is_autocast_enabled()
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        # Match the casts and eight-column alignment otherwise repeated
        # inside each layer by PyTorch's efficient attention dispatcher.
        def pack(value):
            packed = value.bfloat16()
            if length % 8:
                packed = F.pad(packed, (0, -length % 8))[..., :length]
            return packed

        return pack(global_mask), pack(local_mask)
    return global_mask, local_mask


class _MaskPlan:
    def __init__(self, encoder):
        self.encoder = encoder
        self._tiles = {}
        self.global_mask = None

    def halo(self, length, window, device, dtype, block_size):
        key = (length, window, device, dtype, block_size)
        if key not in self._tiles:
            left, right = window
            blocks = (length + block_size - 1) // block_size
            starts = torch.arange(blocks, device=device)[:, None] * block_size
            rows = starts + torch.arange(block_size, device=device)[None, :]
            # For BF16 match the absolute reduction tile boundaries of dense SDPA.
            pad = block_size if torch.is_autocast_enabled() else left
            cols = starts - pad + torch.arange(block_size + 2 * pad, device=device)[None, :]
            allowed = (
                (cols[:, None, :] >= rows[:, :, None] - left)
                & (cols[:, None, :] <= rows[:, :, None] + right)
                & (cols[:, None, :] >= 0)
                & (cols[:, None, :] < length)
            )
            # HF uses a finite negative value in the model weight dtype,
            # even under autocast; retain that dtype and value here.
            mask = torch.zeros(allowed.shape, device=device, dtype=dtype)
            mask.masked_fill_(~allowed, torch.finfo(dtype).min)
            self._tiles[key] = (pad, mask)
        return self._tiles[key]


def _update_attention_mask(self, attention_mask, output_attentions=False):
    if output_attentions or self.config._attn_implementation != "sdpa" or attention_mask.ndim != 2:
        return self._h100_native_update_attention_mask(attention_mask, output_attentions=output_attentions)
    # Only a dense evaluation replay may tile the forward pass. Training
    # retains the original SDPA forward and dropout generator.
    if (
        not self.training
        and not torch.is_grad_enabled()
        and (
            not torch.is_autocast_enabled()
            or (
                torch.get_autocast_dtype("cuda") == torch.bfloat16
                and self.config.local_attention == 128
                and attention_mask.size(1) >= 2048
            )
        )
        and self.dtype == torch.float32
        and attention_mask.size(0) == 1
        and attention_mask.size(1) >= 512
        and dense_capture.get() is True
    ):
        plan = _MaskPlan(self)
        if torch.is_autocast_enabled():
            n = attention_mask.size(1)
            plan.global_mask = torch.zeros((1, 1, n, n), dtype=self.dtype, device=attention_mask.device)
        return plan, plan
    global_mask, local_mask = _masks(self, attention_mask)
    # A100 AMT strips padding before recurrence. A redundant all-zero bias
    # would force efficient SDPA instead of FlashAttention for global layers.
    # Keep evaluation and every masked input on their original path.
    if (
        getattr(self, "_flash_dense_training", False) and self.training
        and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and not torch.cuda.is_current_stream_capturing() and bool((attention_mask == 1).all())
    ):
        global_mask = None
    return global_mask, local_mask


def _attention_forward(self, hidden_states, output_attentions=False, **kwargs):
    plan = kwargs.get("attention_mask")
    if output_attentions or self.config._attn_implementation != "sdpa":
        return self._h100_native_forward(hidden_states, output_attentions=output_attentions, **kwargs)
    batch, length = hidden_states.shape[:2]
    qkv = self.Wqkv(hidden_states).view(batch, length, 3, self.num_heads, self.head_dim)
    cos, sin = self.rotary_emb(qkv, position_ids=kwargs.get("position_ids"))
    query, key, value = rotary(qkv, cos, sin)
    local = self.local_attention != (-1, -1)
    bias = kwargs.get("sliding_window_mask") if local else plan
    if (
        self.training
        and self.local_attention == (64, 64)
        and self.attention_dropout == 0.1
        and torch.is_grad_enabled()
        and torch.is_autocast_enabled()
        and query.dtype == torch.bfloat16
        and batch == 1
        and self.head_dim == 64
        and self.num_heads in (12, 16)
        and 2048 <= length <= 8192
        and isinstance(bias, torch.Tensor)
        and bias.shape == (1, 1, length, length)
        and bias.dtype == query.dtype
        and not bias.requires_grad
        and torch.__version__.split("+")[0] == "2.5.1"
        and not torch.are_deterministic_algorithms_enabled()
        and torch._fused_sdp_choice(query, key, value, bias, self.attention_dropout) == 2
    ):
        # Reuse the native softmax normalizers and Philox counters. Every
        # masked score has zero derivative, including padded input keys.
        if length in (5898, 8192) and not torch.cuda.is_current_stream_capturing():
            output = LocalVJP.apply(query, key, value, bias, self.attention_dropout, self._h100_split)
        else:
            output = LocalVJP.apply(query, key, value, bias, self.attention_dropout)
        output = output.transpose(1, 2).contiguous()
    elif not isinstance(plan, _MaskPlan):
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=bias,
            dropout_p=self.attention_dropout if self.training else 0.0,
        ).transpose(1, 2).contiguous()
    elif local:
        # Every query keeps its original absolute index and complete local
        # neighborhood. No sequence unpadding or rotary reindexing occurs.
        pad, mask = plan.halo(
            length,
            self.local_attention,
            query.device,
            plan.encoder.dtype,
            self._h100_block_size,
        )
        # Treat overlapping halo windows as read-only views. The mask
        # excludes every halo column outside the original sequence.
        blocks, block, _ = mask.shape
        extra = blocks * block - length

        def windows(value, border):
            tokens = value.transpose(1, 2).squeeze(0)
            if border or extra:
                tokens = F.pad(tokens, (0, 0, 0, 0, border, border + extra))
            return tokens.unfold(0, block + 2 * border, block).permute(0, 1, 3, 2)

        packed_query = windows(query, 0)
        packed_key = windows(key, pad)
        packed_value = windows(value, pad)
        packed_mask = mask[:, None]
        output = F.scaled_dot_product_attention(
            packed_query,
            packed_key,
            packed_value,
            attn_mask=packed_mask,
            dropout_p=0.0,
        )
        output = output.transpose(1, 2).reshape(batch, blocks * block, self.all_head_size)
        output = output[:, :length]
    else:
        output = (
            F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=plan.global_mask,
                dropout_p=0.0,
            )
            .transpose(1, 2)
            .contiguous()
        )
    output = output.reshape(batch, length, self.all_head_size)
    return (self.out_drop(self.Wo(output)),)


def install_backbone(model):
    """Accelerate only SDPA encoders. FA2 encoders keep their native kernels."""
    from transformers.models.modernbert.modeling_modernbert import ModernBertModel

    install_mlp(model)
    for encoder in model.modules():
        if not isinstance(encoder, ModernBertModel) or encoder.config._attn_implementation != "sdpa":
            continue
        if hasattr(encoder, "_h100_native_update_attention_mask"):
            continue
        encoder._h100_native_update_attention_mask = encoder._update_attention_mask
        encoder._update_attention_mask = MethodType(_update_attention_mask, encoder)
        split = LocalForward()
        for layer in encoder.layers:
            attn = getattr(layer, "layer", layer).attn
            attn._h100_native_forward = attn.forward
            attn.forward = MethodType(_attention_forward, attn)
            attn._h100_block_size = 128
            attn._h100_split = split
    return model
