"""Frozen-proof adapter preserving the native AdamW Python step and CPU work.

Only the selected isolated optimizer call uses a temporary functional dispatch.
All groups are preflighted before mutation; errors after CUDA writes fail closed.
No installed source, flags, clipping, scheduler or zero_grad is changed.
"""
from kernels.model.aot import aot_library
import ctypes
import hashlib
import importlib
import inspect
import math
from pathlib import Path
import threading

import torch
from torch.optim import Optimizer


ROOT = Path("kernels/model/foreach_exact_adamw")
BUILD_ID = b"torch2.5.1-a8d6afb;FP32-foreach;SM80;chunk65536;threads512;ILP4;RN-boundaries;final-FFMA"
MODULE = importlib.import_module("torch.optim.adamw")
NATIVE = MODULE._multi_tensor_adamw


class Descriptor(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("p", "g", "m", "v")] + [
        ("length", ctypes.c_int64), ("correction", ctypes.c_float), ("step", ctypes.c_float)]


class Constants(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float) for name in ("decay", "weight", "beta2", "second", "eps")] + [("apply_decay", ctypes.c_int)]


def native_source_hash():
    return hashlib.sha256(inspect.getsource(NATIVE).encode()).hexdigest()


def f32(value):
    return ctypes.c_float(value).value


def versions(frozen):
    result = []
    for parameter in frozen.parameters:
        state = frozen.optimizer.state.get(parameter, {})
        result.append({"p": parameter._version,
                       "m": state["exp_avg"]._version if "exp_avg" in state else None,
                       "v": state["exp_avg_sq"]._version if "exp_avg_sq" in state else None,
                       "step": state["step"]._version if "step" in state else None})
    return result


def version_delta(before, after):
    return [{key: None if value is None else other[key] - value for key, value in row.items()}
            for row, other in zip(before, after)]


def native_witnesses():
    """Fixed float32 bit data, not executable payloads; installed ops are oracle."""
    def tensor(bits, count):
        return torch.tensor([bits] * count, dtype=torch.uint32).view(torch.float32).cuda()
    def bits(value):
        return [int(item) & 0xFFFFFFFF for item in value.view(torch.int32).cpu().tolist()]
    result = []
    with torch.no_grad():
        for count in (8, 7):
            m, g = tensor(0xBBBE8957, count), tensor(0x3D93CE2C, count)
            prior = m._version
            torch._foreach_lerp_([m], [g], 1 - 0.9)
            observed = bits(m)
            assert observed == [0x3B0202EF] * count, ("native lerp FMA witness", count, observed)
            result.append({"case": "lerp_final_FMA", "count": count, "bits": hex(observed[0]), "version_delta": m._version - prior})
            v, g = tensor(0x38284BBE, count), tensor(0xBE159264, count)
            torch._foreach_mul_([v], 0.999)
            torch._foreach_addcmul_([v], [g], [g], 1 - 0.999)
            observed = bits(v)
            assert observed == [0x3880CEA9] * count, ("native v FMA witness", count, observed)
            result.append({"case": "separate_v_decay_then_square_and_FMA", "count": count, "bits": hex(observed[0])})
            numerator, denominator = tensor(0x3C1129D1, count), tensor(0x3D816E06, 1)
            torch._foreach_div_([numerator], [float(denominator.cpu().item())])
            observed = bits(numerator)
            assert observed == [0x3E0F8F4D] * count, ("native scalar-list div witness", count, observed)
            result.append({"case": "scalar_list_true_division", "count": count, "bits": hex(observed[0])})
            p, m, d = tensor(0xBA780C90, count), tensor(0xBF25AEAC, count), torch.ones(count, device="cuda")
            step = float(tensor(0xB9187420, 1).cpu().item())
            torch._foreach_addcdiv_([p], [m], [d], [step])
            observed = bits(p)
            assert observed == [0xBA5F61D9] * count, ("native addcdiv FMA witness", count, observed)
            result.append({"case": "division_then_final_addcdiv_FMA", "count": count, "bits": hex(observed[0])})
    return result


class ExactForeachProof:
    def __init__(self, source_hash, expected_deltas):
        assert torch.__version__ == "2.5.1+cu121" and native_source_hash() == source_hash
        assert ctypes.sizeof(Descriptor) == 48 and ctypes.sizeof(Constants) == 24
        self.expected_deltas = expected_deltas
        self.lock = threading.Lock()
        self.fallbacks = []
        self.calls = 0
        self.launches = 0
        self.lib = ctypes.CDLL(str(aot_library("foreach_exact_adamw/foreach_exact_adamw.cu", "libforeach_exact_adamw.so", cxx=14)))
        self.lib.exact_adamw_build_id.restype = ctypes.c_char_p
        assert self.lib.exact_adamw_build_id() == BUILD_ID
        self.lib.exact_adamw_attributes.argtypes = [ctypes.POINTER(ctypes.c_int)]
        attrs = (ctypes.c_int * 3)()
        assert self.lib.exact_adamw_attributes(attrs) == 0 and attrs[0] == 80
        self.attributes = {"binaryVersion": attrs[0], "registers": attrs[1], "kernel_parameter_bytes": attrs[2]}
        self.lib.exact_adamw_launch.argtypes = [ctypes.POINTER(Descriptor), ctypes.c_int, Constants, ctypes.c_size_t]
        self.lib.exact_adamw_launch.restype = ctypes.c_int

    def preflight(self, frozen):
        optimizer = frozen.optimizer
        if type(optimizer) is not torch.optim.AdamW or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
            return None, "requires isolated no-grad native AdamW outside capture"
        if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
            return None, "optimizer hooks require original native"
        if torch.get_default_dtype() != torch.float32:
            return None, "default scalar dtype differs"
        plans, ranges, cpu_steps, storages = [], [], set(), set()
        for group in optimizer.param_groups:
            if (group.get("foreach") is False or group.get("fused") is True or group.get("amsgrad") or group.get("maximize") or group.get("capturable") or group.get("differentiable") or
                group["betas"] != (0.9, 0.999) or not all(type(group[name]) is float and math.isfinite(group[name]) and group[name] >= 0 for name in ("lr", "eps", "weight_decay")) or group["eps"] == 0):
                return None, "unsupported native group options"
            active = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = optimizer.state.get(parameter)
                if state is None or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                    return None, "native lazy or unfamiliar state"
                values = (parameter, parameter.grad, state["exp_avg"], state["exp_avg_sq"])
                if not all(value.dtype == torch.float32 and value.device.type == "cuda" and value.device.index == torch.cuda.current_device() and value.layout == torch.strided and value.is_contiguous() and value.numel() == parameter.numel() and value.numel() > 0 for value in values):
                    return None, "requires same-device FP32 dense contiguous state"
                if not all(value.shape == parameter.shape and value.stride() == parameter.stride() for value in values):
                    return None, "native layout differs"
                if any(value.is_neg() or value.is_conj() or value._is_view() or value.storage_offset() != 0 for value in values):
                    return None, "lazy metadata or view tensors require native"
                if any(value.requires_grad for value in values[1:]):
                    return None, "gradient or moment requires autograd"
                step = state["step"]
                if step.device.type != "cpu" or step.dtype != torch.float32 or step.shape != torch.Size([]) or step.requires_grad:
                    return None, "requires native CPU FP32 step scalar"
                value = float(step.item())
                if not math.isfinite(value) or value < 0 or value >= 2**24 or value != int(value) or step.data_ptr() in cpu_steps:
                    return None, "invalid or aliased CPU step"
                cpu_steps.add(step.data_ptr())
                for tensor in values:
                    storage = tensor.untyped_storage()
                    if storage._cdata in storages or storage.nbytes() != tensor.numel() * tensor.element_size():
                        return None, "shared or oversized storage requires native"
                    storages.add(storage._cdata)
                    ranges.append((tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()))
                active.append((parameter, parameter.grad, state["exp_avg"], state["exp_avg_sq"], step))
            plans.append((group, active))
        ranges.sort()
        if any(previous[1] > following[0] for previous, following in zip(ranges, ranges[1:])):
            return None, "state or gradient storage overlaps"
        return plans, None

    @torch.no_grad()
    def __call__(self, frozen):
        # This proof invokes the original optimizer step, preserving its CPU
        # wrapper/hooks/capture-health/functional dispatch. Only its selected
        # foreach GPU implementation is temporarily replaced in this process.
        plans, reason = self.preflight(frozen)
        if plans is None:
            self.fallbacks.append(reason)
            return frozen.trainer.optimizer.step()
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent proof optimizer call is unsupported")
        try:
            return self._execute(frozen, plans)
        finally:
            self.lock.release()

    def _execute(self, frozen, plans):
        cursor = [0]
        before = versions(frozen)
        expected_step_deltas = [delta if parameter.grad is not None else
            {key: None if value is None else 0 for key, value in row.items()}
            for parameter, delta, row in zip(frozen.parameters, self.expected_deltas, before)]
        stream = torch.cuda.current_stream().cuda_stream
        owner_thread = threading.get_ident()
        self.calls += 1
        def replacement(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, **options):
            if threading.get_ident() != owner_thread:
                return NATIVE(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, **options)
            index = cursor[0]
            cursor[0] += 1
            group, expected = plans[index]
            actual = tuple(zip(params, grads, exp_avgs, exp_avg_sqs, state_steps))
            assert len(actual) == len(expected) and all(all(a is b for a, b in zip(row, old)) for row, old in zip(actual, expected))
            assert not max_exp_avg_sqs and grad_scale is None and found_inf is None and not options["has_complex"]
            assert options["lr"] == group["lr"] and options["beta1"] == 0.9 and options["beta2"] == 0.999
            if not params:
                return
            grouped = Optimizer._group_tensors_by_device_and_dtype([params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps])
            for tensors, _ in grouped.values():
                ps, gs, ms, vs, _, steps = tensors
                # Identical installed noncapturable CPU-step expression/order.
                torch._foreach_add_(steps, torch.tensor(1.0, device="cpu"), alpha=1.0)
                beta1, beta2 = options["beta1"], options["beta2"]
                correction1 = [1 - beta1 ** float(step.item()) for step in steps]
                correction2 = [1 - beta2 ** float(step.item()) for step in steps]
                step_size = [(options["lr"] / value) * -1 for value in correction1]
                correction_sqrt = [value**0.5 for value in correction2]
                descriptors = (Descriptor * len(ps))(*[Descriptor(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel(), f32(correction), f32(size))
                    for p, g, m, v, correction, size in zip(ps, gs, ms, vs, correction_sqrt, step_size)])
                constants = Constants(f32(1 - options["lr"] * options["weight_decay"]), f32(1 - beta1), f32(beta2), f32(1 - beta2), f32(options["eps"]), int(options["weight_decay"] != 0))
                launches = self.lib.exact_adamw_launch(descriptors, len(ps), constants, stream)
                if launches < 0:
                    raise RuntimeError(f"Fail-closed AOT optimizer status {launches}; no native retry")
                self.launches += launches
            # Direct pointer writes need the native mutation bookkeeping.
            increments = []
            flat_map = {id(parameter): delta for parameter, delta in zip(frozen.parameters, self.expected_deltas)}
            for p, _, m, v, _ in actual:
                for tensor, key in ((p, "p"), (m, "m"), (v, "v")):
                    increments.extend([tensor] * flat_map[id(p)][key])
            if increments:
                torch.autograd.graph.increment_version(increments)
        assert MODULE._multi_tensor_adamw is NATIVE
        MODULE._multi_tensor_adamw = replacement
        try:
            result = frozen.trainer.optimizer.step()
            assert cursor[0] == len(plans)
            assert version_delta(before, versions(frozen)) == expected_step_deltas
            return result
        finally:
            MODULE._multi_tensor_adamw = NATIVE
