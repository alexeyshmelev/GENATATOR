"""One-query T5Gemma decoding for the A100, PyTorch 2.5.1 and Transformers 4.55.4."""

from contextlib import ExitStack
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.utils.stateless import _reparametrize_module

from .h100.decoder import _Generation
from .model.gemma_attention import AttentionScope
from .selected.core import method


@triton.jit
def _copy_window(X, Out, Start, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(Start) * 256
    tl.store(Out + offset, tl.load(X + base + offset))


class _SlidingGeneration(_Generation):
    def _shift_cache(self):
        # The next decoder call overwrites the last self-attention slot.
        for layer in self.cache.self_attention_cache.layers:
            for t in (layer.keys, layer.values):
                t[:, :, :-1].copy_(t[:, :, 1:].clone())
        if self.cross:
            # The encoder window is contiguous. Read its offset on device so
            # the same CUDA graph works even after it reaches the right edge.
            start = (self.pos - self.context + 1).clamp(max=self.length - self.span)
            last = start + self.span - 1
            token = self.encoder.index_select(1, last)
            for i, layer in enumerate(self.cache.cross_attention_cache.layers):
                attn = self.head.decoder.layers[i].cross_attn
                for j, t in enumerate((layer.keys, layer.values)):
                    src = self.cross[2 * i + j]
                    # Preserve native single-token projection rounding when a
                    # new key/value enters the window. A batched GEMM differs.
                    project = attn.k_proj if j == 0 else attn.v_proj
                    src.index_copy_(1, last, project(token))
                    if src.is_contiguous() and t.transpose(1, 2).is_contiguous() and t.numel() % 2048 == 0:
                        _copy_window[(t.numel() // 2048,)](src, t, start, 2048)
                    else:
                        values = src.index_select(1, self._indices())
                        t.copy_(values.view(1, self.span, 4, 64).transpose(1, 2))


@triton.jit
def _rms(X, Weight, Out, eps: tl.constexpr):
    cols = tl.arange(0, 256)
    x = tl.load(X + cols).to(tl.float32)
    w = tl.load(Weight + cols).to(tl.float32)
    # Match the single-row ATen mean reduction. Each of 64 threads sums
    # four values, then the two warps combine before pairwise reduction.
    even, odd = tl.split(tl.reshape(x * x, (2, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    sums = tl.sum(a + b + c + d, axis=0)
    l16, r16 = tl.split(tl.reshape(sums, (16, 2)))
    l8, r8 = tl.split(tl.reshape(l16 + r16, (8, 2)))
    l4, r4 = tl.split(tl.reshape(l8 + r8, (4, 2)))
    l2, r2 = tl.split(tl.reshape(l4 + r4, (2, 2)))
    mean = tl.sum(l2 + r2, axis=0) * (1.0 / 256)
    tl.store(Out + cols, (x * tl.rsqrt(mean + eps)) * (1.0 + w))


def _normalize(self, x):
    if x.shape != (1, 1, 256) or not x.is_contiguous():
        return type(self).forward(self, x)
    out = torch.empty_like(x)
    _rms[(1,)](x, self.weight, out, self.eps, num_warps=1, enable_fp_fusion=False)
    return out


@triton.jit
def _scores(Q, K, Mask, Max, Scores):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * 64 + tl.arange(0, 64)
    dim = tl.arange(0, 64)
    q = tl.load(Q + head * 64 + dim)
    k = tl.load(K + (head * 8192 + col[:, None]) * 64 + dim[None, :])
    # Replicating the single query lets tensor cores use the native dot order.
    products = tl.dot(tl.broadcast_to(q[None, :], (16, 64)), tl.trans(k))
    values = tl.max(products, 0)
    scores = (values * 0.125 + tl.load(Mask + col).to(tl.float32)) * 1.4426950408889634
    tl.store(Scores + head * 8192 + col, scores)
    tl.store(Max + head * 128 + tile, tl.max(scores, 0))


@triton.jit
def _probabilities(Max, Scale, Sums, Scores, Prob):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * 64 + tl.arange(0, 64)
    order = tl.arange(0, 128)
    maxima = tl.load(Max + head * 128 + order)
    prev = tl.max(tl.where(order < tile, maxima, -float("inf")), axis=0)
    current = tl.maximum(prev, tl.load(Max + head * 128 + tile))
    tl.store(Scale + head * 128 + tile, tl.exp2(prev - current))
    prob = tl.exp2(tl.load(Scores + head * 8192 + col) - current)
    # Match the two 32-key warps, four lanes per row and pairwise lane
    # reduction of efficient SDPA. Reordering this sum can flip a later token.
    left, right = tl.split(tl.reshape(prob, (2, 4, 4, 2)))
    u0, u1 = tl.split(tl.reshape(tl.permute(left, (0, 2, 1)), (2, 4, 2, 2)))
    v0, v1 = tl.split(tl.reshape(tl.permute(right, (0, 2, 1)), (2, 4, 2, 2)))
    l0, l2 = tl.split(u0)
    l1, l3 = tl.split(u1)
    r0, r2 = tl.split(v0)
    r1, r3 = tl.split(v1)
    lanes = l0 + r0 + l1 + r1 + l2 + r2 + l3 + r3
    even, odd = tl.split(tl.reshape(lanes, (2, 2, 2)))
    a, b = tl.split(even + odd)
    tl.store(Sums + head * 256 + tile * 2 + tl.arange(0, 2), a + b)
    tl.store(Prob + head * 8192 + col, prob.to(tl.bfloat16))


@triton.jit
def _combine(Prob, Scale, Sums, V, Out, Mask):
    head = tl.program_id(0)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.arange(0, 64)
    accum = tl.zeros([16, 16], tl.float32)
    denominator = 0.
    # Generation uses a contiguous valid prefix in the 8,192-slot self cache.
    active = tl.sum((tl.load(Mask + tl.arange(0, 128) * 64) == 0).to(tl.int32), axis=0)
    # Unroll four tiles in order. Any remaining masked tiles in the group
    # have zero probability and unit rescaling.
    for first in range(0, active, 4):
        for i in tl.static_range(4):
            tile = first + i
            scale = tl.load(Scale + head * 128 + tile)
            v = tl.load(V + (head * 8192 + tile * 64 + d[:, None]) * 64 + cols[None, :])
            p = tl.load(Prob + head * 8192 + tile * 64 + d)
            accum = tl.dot(tl.broadcast_to(p[None, :], (16, 64)), v, accum * scale)
            denominator = denominator * scale + tl.load(Sums + head * 256 + tile * 2)
            denominator += tl.load(Sums + head * 256 + tile * 2 + 1)
    reciprocal = tl.div_rn(tl.full([16], 1., tl.float32), tl.broadcast_to(denominator, (16,)))
    tl.store(Out + head * 64 + cols, (tl.max(accum, axis=0) * reciprocal).to(tl.bfloat16))


def _attention(q, k, v, mask, scale):
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    if k.shape != (1, 4, 8192, 64) or q.shape != (1, 4, 1, 64) or scale != 0.125:
        return F.scaled_dot_product_attention(q, k.contiguous(), v.contiguous(), attn_mask=mask, scale=scale)
    maxima = q.new_empty((4, 128), dtype=torch.float32)
    scores = q.new_empty((4, 8192), dtype=torch.float32)
    prob = q.new_empty((4, 8192))
    factors = torch.empty_like(maxima)
    sums = q.new_empty((4, 128, 2), dtype=torch.float32)
    out = torch.empty_like(q)
    _scores[(4, 128)](q.contiguous(), k.contiguous(), mask, maxima, scores, num_warps=1, enable_fp_fusion=False)
    _probabilities[(4, 128)](maxima, factors, sums, scores, prob, num_warps=1, enable_fp_fusion=False)
    _combine[(4, 4)](prob, factors, sums, v.contiguous(), out, mask,
                     num_warps=1, num_stages=3, enable_fp_fusion=False)
    return out


def _generate(self, projected):
    if (self.training or torch.is_grad_enabled() or projected.shape[1] < 8192
            or projected.dtype != torch.bfloat16 or not projected.is_cuda
            or not torch.is_autocast_enabled() or torch.cuda.is_current_stream_capturing()):
        return self._graph_generate(projected)
    with torch.inference_mode(False), torch.no_grad():
        # Keep the buffers alive across CUDA graph replays. Refresh the casts
        # on each request so a new checkpoint never reuses stale weights.
        casts = self._a100_casts
        for name, layer in self.named_modules():
            if isinstance(layer, torch.nn.Linear):
                key = name + ".weight"
                if key not in casts or casts[key].device != layer.weight.device:
                    casts[key] = layer.weight.detach().bfloat16()
                else:
                    casts[key].copy_(layer.weight)
        with ExitStack() as stack:
            stack.enter_context(_reparametrize_module(self, casts, tie_weights=True, strict=False))
            stack.enter_context(AttentionScope(self, _attention).scope())
            for layer in self.decoder.modules():
                if type(layer).__name__ == "T5GemmaRMSNorm":
                    stack.enter_context(method(layer, "forward", _normalize))
            return self._graph_generate(projected)


def install(head):
    config = head.decoder.config
    if (head.context_size == 8192 and config.num_attention_heads == config.num_key_value_heads == 4
            and config.hidden_size == 256 and config.head_dim == 64 and config._attn_implementation == "sdpa"):
        head._generation_class = _SlidingGeneration
        head._a100_casts = {}
        head._graph_generate = head._generate_single
        head._generate_single = MethodType(_generate, head)
