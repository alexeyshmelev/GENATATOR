"""One fixed-size training tape per encoder. No optimizer or task mixing in capture."""

import weakref
from types import MethodType

import torch
from torch.autograd.function import once_differentiable


class _VJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, ids, mask, *parameters):
        plan.ids.copy_(ids)
        plan.mask.copy_(mask)
        plan.forward.replay()
        ctx.plan = plan
        plan.live = weakref.ref(ctx)
        plan.calls += 1
        return plan.features.detach().clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        plan = ctx.plan
        plan.incoming.copy_(upstream)
        plan.backward.replay()
        # The next head's VJP must never overwrite a previous task's gradient.
        if plan.shared:
            # Native gradient buffers are independently aligned. A single
            # unaligned view can alter the reduction path in gradient clipping.
            values = [torch.empty_like(g, memory_format=torch.contiguous_format) for g in plan.used]
        else:
            storage = plan.features.new_empty(plan.numel, dtype=torch.float32)
            values = [part.view_as(g) for part, g in zip(storage.split(plan.sizes), plan.used)]
        torch._foreach_copy_(values, plan.used)
        it = iter(values)
        return (None, None, None, *(next(it) if g is not None else None for g in plan.gradients))


class _Tape:
    def __init__(self, module, run, ids, mask):
        self.ids = ids.clone()
        self.mask = mask.clone()
        self.params = tuple(module.parameters())
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.calls = 0
        self.live = None
        self.stream = torch.cuda.Stream(device=ids.device)
        self.stream.wait_stream(torch.cuda.current_stream())
        autocast = torch.is_autocast_enabled()
        dtype = torch.get_autocast_dtype("cuda")
        # A recurrent forward uses the same autocast leaf across segments.
        # Give each capture its own cache keys while reading the live FP32
        # storage. Reusing an outer cached cast would freeze stale weights.
        shared = autocast and torch.is_autocast_cache_enabled() and 0 < module._h100_segment < ids.size(1)
        self.shared = shared

        def forward():
            with torch.autocast("cuda", enabled=autocast, dtype=dtype, cache_enabled=shared):
                if not shared:
                    return run(self.ids, self.mask), self.params
                from torch.nn.utils.stateless import _reparametrize_module

                leaves = {
                    name: torch.nn.Parameter(p.detach(), requires_grad=p.requires_grad)
                    for name, p in module.named_parameters()
                }
                # Restore in reverse order when a submodule has multiple
                # registered names. Optimizers must retain their exact leaves.
                with _reparametrize_module(module, leaves, tie_weights=True, stack_weights=True):
                    result = run(self.ids, self.mask), tuple(leaves.values())
                if any(a is not b for a,b in zip(module.parameters(),self.params,strict=True)):
                    raise RuntimeError("H100 capture failed to restore parameter identity")
                return result

        def backward(y, g, parameters):
            with torch.autocast("cuda", enabled=False):
                return torch.autograd.grad(y, parameters, g, allow_unused=True, retain_graph=True)

        with torch.random.fork_rng(devices=[ids.device.index]), torch.cuda.stream(self.stream):
            warm, warm_params = forward()
            self.incoming = torch.zeros_like(warm)
            backward(warm, self.incoming, warm_params)
            del warm, warm_params
            with torch.cuda.graph(self.forward, stream=self.stream):
                self.features, self.leaves = forward()
            with torch.cuda.graph(self.backward, stream=self.stream):
                self.gradients = backward(self.features, self.incoming, self.leaves)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.used = [g for g in self.gradients if g is not None]
        self.sizes = [g.numel() for g in self.used]
        self.numel = sum(self.sizes)


def _train(module, ids, mask, compute, eager):
    if (
        not module.training
        or not torch.is_grad_enabled()
        or ids is None
        or mask is None
        or ids.ndim != 2
        or ids.size(0) != 1
        or ids.shape != mask.shape
        or not ids.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return eager()
    if ids.size(1) > module._h100_limit or next(module.parameters()).dtype != torch.float32:
        _reset(module, None)
        return eager()
    key = (
        ids.shape,
        ids.dtype,
        mask.dtype,
        ids.device,
        torch.is_autocast_enabled(),
        torch.is_autocast_cache_enabled(),
        torch.get_autocast_dtype("cuda"),
        torch.cuda.current_stream().cuda_stream,
    )
    if module._h100_key != key:
        module._h100_tape = None
        module._h100_key = key
        return eager()
    tape = module._h100_tape
    # Another chunk may still need the intermediates from this shape.
    if tape is not None and tape.live is not None and tape.live() is not None:
        return eager()
    if tape is None:
        with torch.cuda.device(ids.device):
            tape = _Tape(module, compute, ids, mask)
        module._h100_tape = tape
    return _VJP.apply(tape, ids, mask, *tape.params)


def _compute_plain(encoder, ids, mask):
    if encoder.config._attn_implementation == "flash_attention_2":
        length = ids.shape[1]
        cumulative = torch.arange(2, dtype=torch.int32, device=ids.device) * length
        output = encoder(
            input_ids=ids.view(-1),
            attention_mask=mask,
            cu_seqlens=cumulative,
            max_seqlen=length,
            batch_size=1,
            seq_len=length,
            output_hidden_states=False,
            return_dict=True,
        )
        return output.last_hidden_state.view(1, length, -1)
    return encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state


def _joint_forward(self, input_ids, attention_mask, token_type_ids=None, *, position_ids=None):
    def eager():
        return self._h100_train_forward(
            input_ids, attention_mask, token_type_ids, position_ids=position_ids
        )

    if (
        not self.training
        or position_ids is not None
        or not input_ids.is_cuda
        or input_ids.size(1) > self.limit
        or not bool((attention_mask == 1).all())
    ):
        return eager()
    if self.kind == "amt":

        def run(ids, mask):
            return self.backbone.amt(input_ids=ids, attention_mask=mask).logits
    else:

        def run(ids, mask):
            return _compute_plain(self.backbone._encoder(), ids, mask)

    return _train(self, input_ids, attention_mask, run, eager)


def _single_forward(self, *args, **kwargs):
    # These private encoders are only consumed through .logits by GENATATOR.
    # Preserve native calls that expose extra outputs or carry explicit state.
    def native():
        return self._h100_train_forward(*args, **kwargs)

    ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
    if (
        not self.training
        or not torch.is_grad_enabled()
        or args
        or ids is None
        or mask is None
        or kwargs.keys() - {"input_ids", "attention_mask", "token_type_ids"}
        or not ids.is_cuda
        or torch.distributed.is_initialized()
    ):
        return native()
    if hasattr(self, "memory_cell"):

        def compute(x, m):
            return self._h100_train_forward(input_ids=x, attention_mask=m).logits
    else:
        if not bool((mask == 1).all()):
            return native()

        def compute(x, m):
            return _compute_plain(self._encoder(), x, m)

    from transformers.modeling_outputs import TokenClassifierOutput

    return TokenClassifierOutput(logits=_train(self, ids, mask, compute, lambda: native().logits))


def _reset(module, incompatible):
    module._h100_key = module._h100_tape = None


def install_training(model, joint):
    from genatator_core.backbones import HiddenStateBackbone

    for module in [model.encoder] if joint else model.modules():
        if (
            not joint
            and not isinstance(module, HiddenStateBackbone)
            and not (hasattr(module, "memory_cell") and hasattr(module, "_h100_replay"))
        ):
            continue
        _reset(module, None)
        # Keep the RNG counter of the complete capture within the CUDA
        # generator's 32-bit increment budget for attention dropout.
        recurrent = module.backbone.amt if joint and module.kind == "amt" else module
        segment = getattr(recurrent, "rmt_config", {}).get("segment_size", 0)
        module._h100_segment = segment
        if segment > 0:
            module._h100_limit = min(2 * segment, 2048)
        else:
            plain = module.backbone if joint else module
            module._h100_limit = 8192 if plain.config._attn_implementation == "flash_attention_2" else 4096
        module._h100_train_forward = module.forward
        module.forward = MethodType(_joint_forward if joint else _single_forward, module)
        module.register_load_state_dict_post_hook(_reset)
