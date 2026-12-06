"""Opt-in per-instance AdamW backend for the pinned native Large Trainer.

No process-global Torch function is replaced. Trainer constructs its original
groups; the optimizer is installed through optimizer_cls_and_kwargs before
LambdaLR/Accelerate. Checkpoint defaults/groups/state remain native.
"""
from kernels.model.aot import aot_library
from collections import Counter
import ctypes
import math
from pathlib import Path
import threading

import torch
from torch.optim import Optimizer
from torch.optim.adamw import adamw as native_adamw
from torch.optim.optimizer import _use_grad_for_differentiable

from kernels.model.foreach_exact_adamw.adapter import Descriptor, Constants, f32, native_source_hash, BUILD_ID


SOURCE_HASH = "eb593febd7ca24117e59338e5325e38a649e708c34fe78916c13f9c680012939"
TORCH_COMMIT = "a8d6afb511a69687bbb2b7e88a3cf67917e1697e"
LIBRARY = Path(__file__).resolve().parent / "build/libforeach_exact_adamw.so"


def supported_plan(optimizer):
    """Read-only whole-step preflight, after native hooks/closure, before init."""
    if torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled() or torch._utils.is_compiling():
        return None, "execution mode requires native"
    if torch.get_default_dtype() != torch.float32:
        return None, "default scalar dtype differs"
    if getattr(optimizer, "grad_scale", None) is not None or getattr(optimizer, "found_inf", None) is not None:
        return None, "AMP scaling requires native"
    active_groups, ranges, storages, cpu_steps = [], [], set(), set()
    device = None
    for group in optimizer.param_groups:
        if (group.get("foreach") is False or group.get("fused") is True or group.get("amsgrad") or group.get("maximize") or group.get("capturable") or group.get("differentiable") or
            group["betas"] != (0.9, 0.999) or not all(type(group[name]) is float and math.isfinite(group[name]) for name in ("lr", "eps", "weight_decay")) or
            not 0 < group["lr"] <= 5e-5 or group["eps"] != 1e-8 or group["weight_decay"] not in (0.0, 1e-4)):
            return None, "unsupported native group options"
        active = []
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            if type(parameter) is not torch.nn.Parameter or type(parameter.grad) is not torch.Tensor:
                return None, "tensor subclass dispatch requires native"
            state = optimizer.state.get(parameter)
            if state is None or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                return None, "lazy or unfamiliar native state"
            values = (parameter, parameter.grad, state["exp_avg"], state["exp_avg_sq"])
            if any(type(value) is not torch.Tensor for value in values[1:]) or type(state["step"]) is not torch.Tensor:
                return None, "tensor subclass state requires native"
            if not all(value.dtype == torch.float32 and value.device.type == "cuda" and value.layout == torch.strided and value.is_contiguous() and value.numel() == parameter.numel() and value.numel() > 0 for value in values):
                return None, "requires dense contiguous FP32 CUDA state"
            if device is None:
                device = parameter.device
            if any(value.device != device or value.shape != parameter.shape or value.stride() != parameter.stride() for value in values):
                return None, "device or native layout differs"
            if any(value.is_neg() or value.is_conj() or value._is_view() or value.storage_offset() != 0 for value in values):
                return None, "lazy metadata or view state"
            if any(value.requires_grad for value in values[1:]):
                return None, "gradient or moment requires autograd"
            step = state["step"]
            if (step.device.type != "cpu" or step.dtype != torch.float32 or step.shape != torch.Size([]) or step.requires_grad or
                step.is_neg() or step.is_conj() or step._is_view()):
                return None, "requires native CPU FP32 step scalar"
            number = float(step.item())
            if not math.isfinite(number) or number < 1 or number >= 2**24 or number != int(number) or step.data_ptr() in cpu_steps:
                return None, "cold, invalid or aliased CPU step"
            cpu_steps.add(step.data_ptr())
            for value in values:
                storage = value.untyped_storage()
                if storage._cdata in storages or storage.nbytes() != value.numel() * value.element_size():
                    return None, "shared or oversized state storage"
                storages.add(storage._cdata)
                ranges.append((value.data_ptr(), value.data_ptr() + value.numel() * value.element_size()))
            active.append(values + (step,))
        active_groups.append(active)
    if device is None:
        return None, "no active gradients"
    ranges.sort()
    if any(previous[1] > following[0] for previous, following in zip(ranges, ranges[1:])):
        return None, "state or gradient storage overlaps"
    if device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
        return None, "current device or capture requires native"
    if torch.cuda.get_device_capability(device) != (8, 0):
        return None, "proof supports native SM80 only"
    return active_groups, None


class InstanceBackend:
    """Pointer-only AOT launch; no tensor/scalar plan is cached across steps."""
    def __init__(self):
        self.library = ctypes.CDLL(str(aot_library("foreach_exact_adamw/foreach_exact_adamw.cu", "libforeach_exact_adamw.so", cxx=14)))
        self.library.exact_adamw_build_id.restype = ctypes.c_char_p
        if self.library.exact_adamw_build_id() != BUILD_ID:
            raise RuntimeError("Unexpected exact-AdamW binary")
        self.library.exact_adamw_attributes.argtypes = [ctypes.POINTER(ctypes.c_int)]
        attrs = (ctypes.c_int * 3)()
        if self.library.exact_adamw_attributes(attrs) != 0 or attrs[0] != 80:
            raise RuntimeError("Exact-AdamW binary is not native SM80")
        self.library.exact_adamw_launch.argtypes = [ctypes.POINTER(Descriptor), ctypes.c_int, Constants, ctypes.c_size_t]
        self.library.exact_adamw_launch.restype = ctypes.c_int
        self.launches = 0

    def group(self, params, grads, first, second, max_second, steps, *, lr, beta1, beta2, eps, weight_decay):
        if not params:
            return
        grouped = Optimizer._group_tensors_by_device_and_dtype([params, grads, first, second, max_second, steps])
        stream = torch.cuda.current_stream().cuda_stream
        for tensors, _ in grouped.values():
            ps, gs, ms, vs, _, cpu_steps = tensors
            torch._foreach_add_(cpu_steps, torch.tensor(1.0, device="cpu"), alpha=1.0)
            correction1 = [1 - beta1 ** float(step.item()) for step in cpu_steps]
            correction2 = [1 - beta2 ** float(step.item()) for step in cpu_steps]
            step_size = [(lr / correction) * -1 for correction in correction1]
            correction_sqrt = [correction**0.5 for correction in correction2]
            descriptors = (Descriptor * len(ps))(*[Descriptor(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel(), f32(correction), f32(size))
                for p, g, m, v, correction, size in zip(ps, gs, ms, vs, correction_sqrt, step_size)])
            constants = Constants(f32(1 - lr * weight_decay), f32(1 - beta1), f32(beta2), f32(1 - beta2), f32(eps), int(weight_decay != 0))
            count = self.library.exact_adamw_launch(descriptors, len(ps), constants, stream)
            if count < 0:
                raise RuntimeError(f"Fail-closed exact AdamW status {count}; no native retry after mutation")
            self.launches += count
            # Installed Torch2.5.1 foreach deltas measured by two stock restores:
            # p2 with decay/p1 without; m0; v2; CPU step1 handled above.
            increments = list(ps) + list(vs) + list(vs)
            if weight_decay != 0:
                increments += list(ps)
            torch.autograd.graph.increment_version(increments)


class ExactForeachAdamW(torch.optim.AdamW):
    """Explicit per-instance opt-in, disabled by default; native checkpoints."""
    def __init__(self, *args, exact_enabled=False, **kwargs):
        if exact_enabled and (torch.version.git_version != TORCH_COMMIT or native_source_hash() != SOURCE_HASH):
            raise RuntimeError("Exact AdamW requires the reviewed Torch2.5.1 source")
        self._exact_enabled = bool(exact_enabled)
        self._exact_backend = None
        self._exact_fallbacks = Counter()
        self._exact_fast_steps = 0
        self._exact_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def __setstate__(self, state):
        # Native load_state_dict uses __setstate__. Capability fields are not
        # checkpoint slots; rebuild them without retaining any tensor plan.
        super().__setstate__(state)
        self._exact_enabled = getattr(self, "_exact_enabled", False)
        self._exact_backend = None
        self._exact_fallbacks = getattr(self, "_exact_fallbacks", Counter())
        self._exact_fast_steps = getattr(self, "_exact_fast_steps", 0)
        self._exact_lock = threading.Lock()

    @_use_grad_for_differentiable
    def step(self, closure=None):
        # Native v2.5.1 order. Optimizer's inherited profiler/pre/post hook
        # wrapper surrounds this method exactly once; never nest super().step.
        self._cuda_graph_capture_health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self._exact_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent mutation of one optimizer is unsupported")
        try:
            return self._step_locked(loss)
        finally:
            self._exact_lock.release()

    def _step_locked(self, loss):
        # The same owned lock covers the read-only plan and all mutation.
        plan, reason = supported_plan(self) if getattr(self, "_exact_enabled", False) else (None, "disabled")
        backend = None
        if plan is not None:
            try:
                if self._exact_backend is None:
                    self._exact_backend = InstanceBackend()
                backend = self._exact_backend
            except (OSError, RuntimeError) as error:
                # This is before _init_group, CPU steps or GPU writes.
                plan, reason = None, "binary unavailable: " + str(error)
        if plan is None:
            self._exact_fallbacks[reason] += 1
        for index, group in enumerate(self.param_groups):
            params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps = [], [], [], [], [], []
            amsgrad = group["amsgrad"]
            beta1, beta2 = group["betas"]
            has_complex = self._init_group(group, params_with_grad, grads, amsgrad, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps)
            if plan is not None:
                actual = tuple(zip(params_with_grad, grads, exp_avgs, exp_avg_sqs, state_steps))
                assert len(actual) == len(plan[index]) and all(all(a is b for a, b in zip(row, previous)) for row, previous in zip(actual, plan[index]))
                backend.group(params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
                    lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"], weight_decay=group["weight_decay"])
            else:
                native_adamw(params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
                    amsgrad=amsgrad, beta1=beta1, beta2=beta2, lr=group["lr"], weight_decay=group["weight_decay"],
                    eps=group["eps"], maximize=group["maximize"], foreach=group["foreach"], capturable=group["capturable"],
                    differentiable=group["differentiable"], fused=group["fused"],
                    grad_scale=getattr(self, "grad_scale", None), found_inf=getattr(self, "found_inf", None), has_complex=has_complex)
        if plan is not None:
            self._exact_fast_steps += 1
        return loss

    def exact_status(self):
        return {"enabled": getattr(self, "_exact_enabled", False), "fast_steps": self._exact_fast_steps,
                "fallbacks": dict(self._exact_fallbacks), "kernel_launches": self._exact_backend.launches if self._exact_backend else 0}


def trainer_optimizer_choice(args, model, *, enabled=False):
    """Return HF's original choice unless this pinned native Large scope opts in.

    Pass the result as Trainer(..., optimizer_cls_and_kwargs=...). This occurs
    before the native group construction, LambdaLR and Accelerate preparation.
    """
    from transformers import Trainer
    from genatator_core.sequence_models import GenaModernTranscriptTypeClassifier
    optimizer_class, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    if not enabled:
        return optimizer_class, kwargs
    configurations = [getattr(module, "config", None) for module in model.modules()]
    large = any(getattr(config, "model_type", None) == "modernbert" and getattr(config, "hidden_size", None) == 1024 and getattr(config, "num_hidden_layers", None) == 28 for config in configurations)
    if (optimizer_class is not torch.optim.AdamW or type(model) is not GenaModernTranscriptTypeClassifier or not large or
        not args.bf16 or args.fp16 or args.gradient_accumulation_steps != 1 or args.per_device_train_batch_size != 1 or
        not 0 < args.learning_rate <= 5e-5 or args.adam_epsilon != 1e-8 or args.weight_decay not in (0.0, 1e-4) or
        getattr(args.optim, "value", args.optim) != "adamw_torch" or kwargs.get("betas") != (0.9, 0.999) or
        args.world_size != 1 or getattr(args, "deepspeed", None) or getattr(args, "fsdp", None) or getattr(args, "torch_compile", False) or
        torch.version.git_version != TORCH_COMMIT or native_source_hash() != SOURCE_HASH):
        return optimizer_class, kwargs
    return ExactForeachAdamW, {**kwargs, "exact_enabled": True}
