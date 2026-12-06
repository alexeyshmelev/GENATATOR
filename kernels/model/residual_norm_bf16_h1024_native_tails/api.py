"""Exact dual-output H1024 residual/norm leaf for admitted variable-T tails."""
from kernels.model.aot import aot_library
import ctypes
import torch
import torch.nn.functional as F


def native(residual, branch, gamma, bias=None, eps=1.e-5):
    summed = residual + branch
    normalized = F.layer_norm(summed, (summed.shape[-1],), gamma, bias, eps)
    return summed, normalized.to(torch.bfloat16)


class Leaf:
    def __init__(self):
        self.library = ctypes.CDLL(str(aot_library("residual_norm_bf16_h1024_native_tails/leaf.cu", "libresidual_norm.so")))
        self.library.residual_norm_build_id.restype = ctypes.c_char_p
        assert self.library.residual_norm_build_id() == b"Torch2.5.1-a8d6afb;SM80;N1024;FP32residual+BF16branch;nativeWelford128;gammaonly;BF16out;normalmath;candidate-variable-T21-through1024"
        self.library.residual_norm_attributes.argtypes = [ctypes.POINTER(ctypes.c_int)]
        attrs = (ctypes.c_int * 4)()
        assert self.library.residual_norm_attributes(attrs) == 0 and attrs[0] == 80
        self.attributes = dict(zip(("binary_version", "registers", "local_bytes", "shared_bytes"), list(attrs)))
        self.library.residual_norm_launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_size_t]
        self.library.residual_norm_launch.restype = ctypes.c_int

    def eligible(self, residual, branch, gamma, bias, eps):
        if torch.is_grad_enabled() or bias is not None or eps != 1.e-5:
            return False
        if type(residual) is not torch.Tensor or type(branch) is not torch.Tensor or type(gamma) not in (torch.Tensor, torch.nn.Parameter):
            return False
        if (residual.dtype != torch.float32 or branch.dtype != torch.bfloat16 or gamma.dtype != torch.float32 or
            residual.ndim != 2 or not (21 <= residual.shape[0] <= 1024) or residual.shape[1] != 1024 or branch.shape != residual.shape or
            residual.stride() != (1024, 1) or branch.stride() != (1024, 1) or gamma.shape != (1024,) or gamma.stride() != (1,)):
            return False
        if any(v.device.type != "cuda" or v.device.index != torch.cuda.current_device() or v.is_neg() or v.is_conj() for v in (residual, branch, gamma)):
            return False
        return residual.data_ptr() % 16 == 0 and branch.data_ptr() % 8 == 0 and gamma.data_ptr() % 16 == 0

    def call(self, residual, branch, gamma, *, bias=None, eps=1.e-5, diagnostics=False):
        if not self.eligible(residual, branch, gamma, bias, eps):
            assert not diagnostics
            return native(residual, branch, gamma, bias, eps)
        summed = torch.empty_like(residual)
        normalized = torch.empty_like(branch)
        means = torch.empty((residual.shape[0], 1), dtype=torch.float32, device=residual.device) if diagnostics else None
        rstds = torch.empty_like(means) if diagnostics else None
        status = self.library.residual_norm_launch(residual.data_ptr(), branch.data_ptr(), gamma.data_ptr(), summed.data_ptr(), normalized.data_ptr(),
                                                   means.data_ptr() if means is not None else None, rstds.data_ptr() if rstds is not None else None,
                                                   residual.shape[0], 1024, eps, 1., torch.cuda.current_stream().cuda_stream)
        if status: raise RuntimeError(f"Residual LayerNorm AOT status {status}")
        return (summed, normalized, means, rstds) if diagnostics else (summed, normalized)
