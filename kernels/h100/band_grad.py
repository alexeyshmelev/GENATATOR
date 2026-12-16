"""Native forward plus sparse local backward for eager and captured BF16 attention."""
import ctypes as C
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from .native import library


@lru_cache(maxsize=1)
def _kernel():
    fn = library("band_grad.cu").h100_band_grad
    fn.argtypes = [C.c_void_p]*10 + [C.c_int]*4 + [
        C.c_float, C.c_uint64, C.c_uint64, C.c_void_p, C.c_void_p, C.c_size_t
    ]
    fn.restype = C.c_int
    return fn


class LocalVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, dropout, plan=None):
        batch, heads, length, width = q.shape
        assert batch == 1 and width == 64 and heads <= 32 and length <= 32768
        assert q.shape == k.shape == v.shape and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert bias.shape == (1,1,length,length) and bias.dtype == q.dtype and bias.stride(-1) == 1
        assert q.is_cuda and q.device == k.device == v.device == bias.device
        assert 0 < dropout < 1 and not bias.requires_grad
        if plan is not None:
            assert length in (5898, 8192) and dropout == 0.1
            y, lse, seed, offset = plan(q, k, v, bias)
        else:
            out, lse, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
                q.transpose(1,2), k.transpose(1,2), v.transpose(1,2),
                bias.expand(1,heads,length,length), None, None, None, None, dropout, 0, True
            )
            y = out.transpose(1,2)
        assert seed.device == offset.device and seed.dtype == offset.dtype == torch.int64
        # In graph mode the efficient forward stores its actual seed and
        # intragraph offset on the device on every replay. Retain the tensors
        # and read them in the kernel, never as host scalars or constants.
        ctx.save_for_backward(q,k,v,y,lse,bias,seed,offset)
        ctx.dropout = dropout
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q,k,v,y,lse,bias,seed,offset = ctx.saved_tensors
        if seed.is_cuda:
            assert seed.device == q.device
            random = (0, 0, seed.data_ptr(), offset.data_ptr())
        else:
            random = (int(seed), int(offset), None, None)
        n = q.size(2)
        pad = -n % 64
        delta = q.new_empty((q.size(1), n), dtype=torch.float32)
        values = [torch.nn.functional.pad(x,(0,0,0,pad)).contiguous() if pad else x.contiguous()
                  for x in (q,k,v,dy,y)]
        partial = q.new_empty((9,*values[0].shape),dtype=torch.float32)
        result = q.new_empty((3,*values[0].shape))
        assert lse.dtype == torch.float32 and lse.is_contiguous()
        with torch.cuda.device(q.device):
            err = _kernel()(
                *(t.data_ptr() for t in (*values,bias,lse,delta,partial,result)),
                q.size(1), n, lse.size(-1), bias.stride(-2), ctx.dropout, *random,
                torch.cuda.current_stream().cuda_stream,
            )
        if err:
            raise RuntimeError(f"Local attention VJP CUDA error {err}")
        return (*result[:,:,:,:n,:].unbind(0), *(None for _ in ctx.needs_input_grad[3:]))
