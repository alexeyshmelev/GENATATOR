"""Instance-local GELU gate and paired rotary kernels for dense ModernBERT."""

import ctypes
from functools import lru_cache
from types import MethodType

import torch
from torch.autograd.function import once_differentiable

from .native import library


@lru_cache(maxsize=2)
def _kernel(name, pointers):
    call = getattr(library("pointwise.cu"), name)
    call.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * 3 + [ctypes.c_size_t]
    call.restype = ctypes.c_int
    return call


def _launch(name, *tensors, width, length):
    out = tensors[-1]
    with torch.cuda.device(out.device):
        code = _kernel(name, len(tensors))(
            *(None if t is None else t.data_ptr() for t in tensors),
            width,
            length,
            int(out.dtype == torch.bfloat16),
            torch.cuda.current_stream().cuda_stream,
        )
    if code:
        raise RuntimeError(f"{name} returned CUDA status {code}")


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        width = x.size(-1) // 2
        y = x.new_empty((*x.shape[:-1], width))
        _launch("h100_gate", x, None, y, width=width, length=y.numel())
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _launch("h100_gate", x, dy.contiguous(), dx, width=dy.size(-1), length=dy.numel())
        return dx


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin):
        n, h = qkv.size(1), qkv.size(3)
        pair = qkv.new_empty((2, 1, n, h, 64))
        ctx.save_for_backward(cos, sin)
        _launch("h100_rope", qkv, cos, sin, None, None, None, pair, width=h, length=n)
        return pair[0], pair[1], qkv[:, :, 2]

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        n, h = dq.size(1), dq.size(2)
        dx = dq.new_empty((1, n, 3, h, 64))
        _launch("h100_rope", None, cos, sin, dq.contiguous(), dk.contiguous(), dv.contiguous(),
                dx, width=h, length=n)
        return dx, None, None


def _eligible(x):
    return (
        x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.float32, torch.bfloat16)
        and 0 < x.numel() < 2**31 - 256
    )


def rotary(qkv, cos, sin):
    if (
        _eligible(qkv)
        and qkv.size(0) == 1
        and qkv.size(-1) == 64
        and cos.shape == sin.shape == (1, qkv.size(1), 64)
        and cos.dtype == sin.dtype == qkv.dtype
        and cos.device == sin.device == qkv.device
        and not (sin.requires_grad or cos.requires_grad)
    ):
        q, k, v = Rotate.apply(qkv, cos.contiguous(), sin.contiguous())
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

    q, k, v = qkv.transpose(3, 1).unbind(dim=2)
    return *apply_rotary_pos_emb(q, k, cos, sin), v


def _mlp(self, hidden_states):
    x = self.Wi(hidden_states)
    if _eligible(x):
        y = Gate.apply(x)
    else:
        a, b = x.chunk(2, dim=-1)
        y = self.act(a) * b
    return self.Wo(self.drop(y))


def install_mlp(model):
    from transformers.activations import GELUActivation
    from transformers.models.modernbert.modeling_modernbert import ModernBertMLP

    for layer in model.modules():
        if isinstance(layer, ModernBertMLP) and type(layer.act) is GELUActivation:
            layer.forward = MethodType(_mlp, layer)
