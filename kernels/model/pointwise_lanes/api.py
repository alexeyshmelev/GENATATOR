"""Guarded pointer-only leaf wrappers; no default model replacement."""
from kernels.model.aot import aot_library
import ctypes
from pathlib import Path
import time
import torch
import torch.nn.functional as F


LIBRARY = Path(__file__).resolve().parent / "build/libpointwise.so"
EXPECTED = b"Torch2.5.1;SM80;exact-erf-BF16-round-gate;DPFP64-nu3;ordered-reverse-add;no-fast-math"


class Leaves:
    def __init__(self):
        self.library = ctypes.CDLL(str(aot_library("pointwise_lanes/pointwise.cu", "libpointwise.so")))
        self.library.pointwise_build_id.restype = ctypes.c_char_p
        assert self.library.pointwise_build_id() == EXPECTED
        self.library.geglu_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_size_t]
        self.library.geglu_bf16.restype = ctypes.c_int
        self.library.dpfp_fp32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.library.dpfp_fp32.restype = ctypes.c_int
    def ordinary(self, x, dtype):
        return (type(x) is torch.Tensor and x.device.type == "cuda" and x.device.index == torch.cuda.current_device()
                and x.dtype == dtype and x.layout == torch.strided and x.is_contiguous()
                and not x.is_neg() and not x.is_conj() and not torch.is_grad_enabled())
    def geglu(self, x):
        assert self.ordinary(x, torch.bfloat16) and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1)) and x.shape[-1] % 2 == 0
        width = x.shape[-1] // 2
        assert x.stride(-1) == 1 and x.stride(-2) == 2 * width
        output = torch.empty((*x.shape[:-1], width), device=x.device, dtype=x.dtype)
        status = self.library.geglu_bf16(x.data_ptr(), output.data_ptr(), x.shape[-2], width, torch.cuda.current_stream().cuda_stream)
        if status: raise RuntimeError(f"GeGLU AOT status {status}")
        return output
    def dpfp(self, x):
        assert self.ordinary(x, torch.float32) and x.ndim == 4 and x.shape[:2] == (1, 1) and x.shape[-1] == 64
        assert x.shape[-2] in (20, 1024) and x.stride(-1) == 1 and x.stride(-2) == 64
        output = torch.empty((1, 1, x.shape[-2], 384), dtype=x.dtype, device=x.device)
        status = self.library.dpfp_fp32(x.data_ptr(), output.data_ptr(), x.shape[-2], torch.cuda.current_stream().cuda_stream)
        if status: raise RuntimeError(f"DPFP AOT status {status}")
        return output


def native_geglu(x):
    first, gate = x.chunk(2, dim=-1)
    return F.gelu(first, approximate="none") * gate


def timed_pair(native, candidate, *, pairs=8, calls=100):
    rows = []
    for function in (native, candidate):
        for _ in range(3): function()
    for pair in range(pairs):
        order = ("native", "candidate") if pair % 4 in (0, 3) else ("candidate", "native")
        for mode in order:
            function = native if mode == "native" else candidate
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            started = time.perf_counter()
            for _ in range(calls): output = function()
            end.record()
            end.synchronize()
            rows.append({"pair": pair, "mode": mode, "calls": calls,
                         "stream_ms_per_call": begin.elapsed_time(end) / calls,
                         "complete_wall_ms_per_call": (time.perf_counter() - started) * 1000 / calls})
    means = {mode: {key: sum(row[key] for row in rows if row["mode"] == mode) / pairs
                    for key in ("stream_ms_per_call", "complete_wall_ms_per_call")} for mode in ("native", "candidate")}
    return {"measurements": rows, "summary": means,
            "ratios": {key: means["native"][key] / means["candidate"][key] for key in means["native"]}}
