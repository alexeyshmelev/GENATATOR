"""Instance-local AMT DPFP acceleration without changing recurrent equations.

The original projection, normalization, denominator, correction, and state
updates remain in place. In particular this installer does not change the
native sequence model's autocast policy or the stable token model's FP32 math.
"""

from __future__ import annotations

import ctypes

import torch


def _native_dpfp(value, nu):
    signed = torch.cat((torch.relu(value), torch.relu(-value)), dim=-1)
    rolled = torch.cat([signed.roll(j, dims=-1) for j in range(1, nu + 1)], dim=-1)
    repeated = torch.cat([signed] * nu, dim=-1)
    return repeated * rolled


class _DPFPFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, kernel, nu):
        ctx.save_for_backward(value)
        contiguous_value = value.contiguous()
        output = value.new_empty((*value.shape[:-1], 2 * value.shape[-1] * nu))
        kernel.forward(contiguous_value, output, nu)
        ctx.kernel = kernel
        ctx.nu = nu
        return output

    @staticmethod
    def backward(ctx, gradient):
        (value,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Retain ordinary PyTorch's higher-order derivative support.
            with torch.enable_grad():
                result = _native_dpfp(value, ctx.nu)
                derivative = torch.autograd.grad(result, value, gradient, create_graph=True)[0]
        else:
            value = value.contiguous()
            derivative = torch.empty_like(value)
            ctx.kernel.backward(value, gradient.contiguous(), derivative, ctx.nu)
        return derivative, None, None


class _DPFPKernel:
    def __init__(self, loader):
        self.library = loader("amt_pointwise.cu")
        self.library.amt_dpfp_forward.argtypes = (
            [ctypes.c_void_p] * 2 + [ctypes.c_int] * 4 + [ctypes.c_size_t]
        )
        self.library.amt_dpfp_forward.restype = ctypes.c_int
        self.library.amt_dpfp_backward.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_size_t]
        )
        self.library.amt_dpfp_backward.restype = ctypes.c_int

    def forward(self, value, output, nu):
        width = value.shape[-1]
        with torch.cuda.device(value.device):
            status = self.library.amt_dpfp_forward(
                value.data_ptr(),
                output.data_ptr(),
                value.numel() // width,
                width,
                nu,
                int(value.dtype == torch.bfloat16),
                torch.cuda.current_stream(value.device).cuda_stream,
            )
        if status:
            raise RuntimeError(f"H100 AMT DPFP forward failed: CUDA status {status}")

    def backward(self, value, gradient, output, nu):
        width = value.shape[-1]
        with torch.cuda.device(value.device):
            status = self.library.amt_dpfp_backward(
                value.data_ptr(),
                gradient.data_ptr(),
                output.data_ptr(),
                value.numel() // width,
                width,
                nu,
                torch.cuda.current_stream(value.device).cuda_stream,
            )
        if status:
            raise RuntimeError(f"H100 AMT DPFP backward failed: CUDA status {status}")


class _InstanceDPFP:
    def __init__(self, original, kernel):
        self.original = original
        self.kernel = kernel
        self.nu = int(original.nu)

    def __call__(self, value):
        if (
            value.device.type != "cuda"
            or value.dtype not in (torch.float32, torch.bfloat16)
            or value.shape[-1] < self.nu
            or value.numel() == 0
            or value.numel() * 2 * self.nu >= 2**31
        ):
            return self.original(value)
        if torch.is_grad_enabled() and value.requires_grad:
            if value.dtype != torch.float32:
                # Native BF16 backward rounds intermediate gradient additions.
                return self.original(value)
            return _DPFPFunction.apply(value, self.kernel, self.nu)
        value = value.contiguous()
        output = value.new_empty((*value.shape[:-1], 2 * value.shape[-1] * self.nu))
        self.kernel.forward(value, output, self.nu)
        return output


def install_amt(model, loader=None):
    """Accelerate only DPFP objects belonging to this model, and return model.

    No global symbols, parameter objects, state dictionaries, first-segment
    dispatch, dropout calls, or recurrent memory lifetimes are changed.
    """
    if loader is None:
        from .native import library

        loader = library
    candidates = []
    for module in model.modules():
        phi = getattr(module, "phi", None)
        if isinstance(phi, _InstanceDPFP):
            continue
        if (
            phi is not None
            and type(phi).__name__ == "DPFP"
            and hasattr(phi, "nu")
            and all(hasattr(module, name) for name in ("W_mq", "W_mk", "W_mv", "W_mb", "W_mem"))
        ):
            candidates.append(module)
    if not candidates:
        return model
    kernel = _DPFPKernel(loader)
    for module in candidates:
        module.phi = _InstanceDPFP(module.phi, kernel)
    return model
