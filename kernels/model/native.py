"""Replay existing CUDA kernels without compiling or changing model arithmetic.

Only the reviewed, stateless GENA BertModel encoder is eligible. Training,
AMT, ModernGENA and Caduceus retain the original forward. This deliberately
conservative first implementation stores at most one graph per encoder.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from types import MethodType

import torch


@dataclass
class ExecutionReport:
    enabled: bool
    installed: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    captures: int = 0
    replays: int = 0
    eager_calls: int = 0
    setup_seconds: float = 0.0
    graph_retained_bytes: int = 0

    def fallback(self, reason):
        if reason not in self.fallbacks:
            self.fallbacks.append(reason)


def _map(value, function):
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, dict):
        mapped = {key: _map(item, function) for key, item in value.items()}
        return type(value)(**mapped) if type(value) is not dict else mapped
    if isinstance(value, tuple):
        return tuple(_map(item, function) for item in value)
    if isinstance(value, list):
        return [_map(item, function) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported graph input/output type: {type(value).__name__}")


def _signature(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
    if isinstance(value, dict):
        return tuple((key, _signature(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_signature(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported graph argument: {type(value).__name__}")


class _EncoderGraph:
    def __init__(self, encoder, forward, report):
        self.encoder = encoder
        self.forward = forward
        self.report = report
        self.graph = None
        self.signature = None
        self.failed = False
        self.parameter_signature = None
        self.lock = Lock()
        self.completion = None

    def eager(self, args, kwargs, reason):
        self.report.eager_calls += 1
        self.report.fallback(reason)
        return self.forward(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        if not self.lock.acquire(blocking=False):
            return self.eager(args, kwargs, "concurrent encoder call; original eager forward retained")
        try:
            return self._call(*args, **kwargs)
        finally:
            self.lock.release()

    def _call(self, *args, **kwargs):
        if self.failed:
            return self.eager(args, kwargs, "capture failed; original eager forward retained")
        if torch.is_grad_enabled() or any(module.training for module in self.encoder.modules()):
            return self.eager(args, kwargs, "training or autograd enabled; exact eager RNG/gradients retained")
        if any(module._forward_hooks or module._forward_pre_hooks for module in self.encoder.modules()):
            return self.eager(args, kwargs, "encoder hooks require original eager dispatch")
        parameters = tuple(self.encoder.parameters())
        if not parameters or any(parameter.device.type != "cuda" for parameter in parameters):
            return self.eager(args, kwargs, "encoder is not entirely on CUDA")
        if torch.cuda.is_current_stream_capturing():
            return self.eager(args, kwargs, "external capture is active; nested capture disabled")
        if any(value is not None for name, value in kwargs.items() if name in {"past_key_values", "encoder_hidden_states", "encoder_attention_mask"}):
            return self.eager(args, kwargs, "cache/cross-attention input is outside graph contract")
        try:
            signature = (_signature((args, kwargs)), torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"), torch.is_inference_mode_enabled(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled())
        except TypeError as error:
            return self.eager(args, kwargs, str(error))
        tensors = []
        _map((args, kwargs), lambda tensor: tensors.append(tensor) or tensor)
        device = parameters[0].device
        if any(tensor.device != device for tensor in tensors):
            return self.eager(args, kwargs, "input tensors must share encoder CUDA device")
        parameter_signature = tuple((tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype), str(tensor.device), tensor._version) for tensor in (*parameters, *self.encoder.buffers()))
        if self.graph is not None:
            if parameter_signature != self.parameter_signature:
                return self.eager(args, kwargs, "parameter/buffer version or storage changed; captured graph invalidated")
            if signature != self.signature:
                return self.eager(args, kwargs, "new shape/stride/dtype/autocast signature; bounded graph cache retains first signature")
        else:
            setup_started = perf_counter()
            memory_before = torch.cuda.memory_allocated(device)
            self.signature = signature
            self.parameter_signature = parameter_signature
            self.static_args, self.static_kwargs = _map((args, kwargs), lambda tensor: tensor.detach().clone())
            try:
                with torch.cuda.device(device):
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self.forward(*self.static_args, **self.static_kwargs)
                    torch.cuda.current_stream(device).wait_stream(stream)
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=stream):
                        self.static_output = self.forward(*self.static_args, **self.static_kwargs)
                    # Check output support before accepting this graph.
                    _map(self.static_output, lambda tensor: tensor)
                self.report.captures += 1
                torch.cuda.current_stream(device).synchronize()
                self.report.setup_seconds += perf_counter() - setup_started
                self.report.graph_retained_bytes += max(0, torch.cuda.memory_allocated(device) - memory_before)
            except (RuntimeError, TypeError) as error:
                self.graph = None
                self.failed = True
                message = str(error).lower()
                if any(marker in message for marker in ("device-side assert", "illegal memory access", "launch failure", "out of memory")):
                    # Do not silently retry after a fatal CUDA error or memory exhaustion.
                    raise
                return self.eager(args, kwargs, f"CUDA graph unavailable: {type(error).__name__}: {error}")
        current_stream = torch.cuda.current_stream(device)
        if self.completion is not None:
            current_stream.wait_event(self.completion)
        sources = []
        destinations = []
        _map((args, kwargs), lambda tensor: sources.append(tensor) or tensor)
        _map((self.static_args, self.static_kwargs), lambda tensor: destinations.append(tensor) or tensor)
        for source, destination in zip(sources, destinations):
            destination.copy_(source)
        self.graph.replay()
        self.report.replays += 1
        # A caller's output must remain valid after subsequent replay.
        result = _map(self.static_output, lambda tensor: tensor.clone())
        self.completion = torch.cuda.Event()
        self.completion.record(current_stream)
        return result


@contextmanager
def optimized(model, *, model_cfg=None, enabled=False):
    """Temporarily replay GENA encoder kernels for no-grad inference only.

    The model object, parameters, buffers, state-dict keys, outer recurrence,
    pooling, loss, batch, attention and context remain unchanged. No source
    generation or additional compilation is used. Use one context per worker;
    Replay/copy/clone calls are ordered across CUDA streams. Concurrent model
    mutation (including checkpoint loading, training, or optimizer updates)
    remains unsupported, as for the original model. Parameter/buffer version
    changes invalidate replay conservatively, including in-place checkpoint
    reloads. Mutations through unsafe `.data` or external raw pointers cannot
    be tracked; exit this context before such operations. Graph storage stays
    bounded to the first successful signature and is released on context exit.
    """
    report = ExecutionReport(enabled=enabled)
    replacements = []
    model_cfg = model_cfg or {}
    family = model_cfg.get("family", "unknown")
    kind = model_cfg.get("backbone_kind", family)
    if not enabled:
        report.fallback("disabled; original forward")
    elif kind != "gena" or family not in {"plain", "rmt"}:
        reason = {
            "amt": "AMT mutable associative recurrence and explicit FP32 memory retain eager execution",
            "caduceus": "Caduceus custom Mamba/autograd kernels retain native eager execution",
        }.get(family, "ModernGENA stock reference compilation/attention remains unchanged")
        report.fallback(reason)
    else:
        for name, module in model.named_modules():
            if type(module).__name__ != "HiddenStateBackbone" or getattr(module, "backbone_kind", None) != "gena":
                continue
            encoder = module._encoder()
            config = encoder.config
            if type(encoder).__name__ != "BertModel" or bool(getattr(config, "is_decoder", False)) or getattr(config, "position_embedding_type", "absolute") != "absolute":
                report.fallback(f"{name}: unreviewed encoder variant retains eager execution")
                continue
            if any(child._forward_hooks or child._forward_pre_hooks for child in encoder.modules()):
                report.fallback(f"{name}: encoder hooks require ordinary eager dispatch")
                continue
            original = encoder.forward
            graph = _EncoderGraph(encoder, original, report)
            had_instance_forward = "forward" in encoder.__dict__
            previous = encoder.__dict__.get("forward")

            def graph_forward(self, *args, _graph=graph, **kwargs):
                return _graph(*args, **kwargs)

            encoder.forward = MethodType(graph_forward, encoder)
            replacements.append((encoder, had_instance_forward, previous))
            report.installed.append(name)
        if not replacements:
            report.fallback("no eligible reviewed GENA hidden-state encoder found")
    try:
        yield report
    finally:
        for encoder, had_instance_forward, previous in replacements:
            if had_instance_forward:
                encoder.forward = previous
            else:
                del encoder.forward


def make_adamw(parameters, *, enabled=False, **kwargs):
    """Construct stock AdamW; optionally select PyTorch's prebuilt fused path.

    Callers retain their original parameter groups, defaults, scheduler and
    GradScaler call sequence. This is separate from the inference context and
    requires campaign-specific numerical validation before activation.
    """
    if enabled:
        if kwargs.get("foreach") is True or kwargs.get("differentiable") is True:
            raise ValueError("fused AdamW is incompatible with foreach=True or differentiable=True")
        parameters = [dict(item, params=list(item["params"])) if isinstance(item, dict) else item for item in parameters]
        flat = [parameter for item in parameters for parameter in (item["params"] if isinstance(item, dict) else [item])]
        if any(parameter.device.type != "cuda" or parameter.dtype not in {torch.float32, torch.bfloat16} for parameter in flat):
            raise ValueError("Fused AdamW candidate is restricted to CUDA FP32/BF16 parameters; FP16 scaler skip semantics are unvalidated")
        kwargs["fused"] = True
    return torch.optim.AdamW(parameters, **kwargs)
