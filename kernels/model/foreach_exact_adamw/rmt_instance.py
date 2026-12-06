"""Separate explicit Large RMT opt-in; Direct-only choice stays unchanged.

Reuses the exact typed optimizer, per-step whole-plan safety guards and native
fallback/checkpoint interface. This proof scope is certified by one pinned
native RMT endpoint/layout report; no model/Trainer default is changed.
"""
import hashlib
import torch
from kernels.model.foreach_exact_adamw.instance import ExactForeachAdamW, TORCH_COMMIT, SOURCE_HASH
from kernels.model.foreach_exact_adamw.adapter import native_source_hash

# SHA-256 of the ordered parameter name, shape, stride, dtype and grad flags
# from the qualified 174-parameter Large RMT model layout.
LAYOUT_SHA = "89109f9fe1df89daa0a49439afb0944bd89928c87f184c6a9da8e80264646c5d"


def trainer_rmt_optimizer_choice(args, model, *, enabled=False):
    """Use native HF choice unless this pinned RMT transfer explicitly opts in."""
    from transformers import Trainer
    from genatator_core.sequence_models import RMTTranscriptTypeClassifier
    from genatator_core.backbones import HiddenStateBackbone
    native_class, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, model)
    if not enabled:
        return native_class, kwargs
    if type(model) is not RMTTranscriptTypeClassifier or type(model.model) is not HiddenStateBackbone:
        return native_class, kwargs
    config = model.model._encoder().config
    if (native_class is not torch.optim.AdamW or model.model.backbone_kind != "moderngena" or
        getattr(config, "model_type", None) != "modernbert" or getattr(config, "hidden_size", None) != 1024 or
        getattr(config, "num_hidden_layers", None) != 28 or config.reference_compile is not False or
        (model.segment_size, model.num_mem_tokens, model.bptt_depth, model.max_n_segments) != (1024, 20, -1, 10000) or
        not args.bf16 or args.fp16 or args.gradient_accumulation_steps != 1 or args.per_device_train_batch_size != 1 or args.world_size != 1 or
        not 0 < args.learning_rate <= 5e-5 or args.adam_epsilon != 1e-8 or args.weight_decay not in (0., 1e-4) or
        getattr(args.optim, "value", args.optim) != "adamw_torch" or kwargs.get("betas") != (.9, .999) or
        getattr(args, "deepspeed", None) or getattr(args, "fsdp", None) or getattr(args, "torch_compile", False) or
        torch.version.git_version != TORCH_COMMIT or native_source_hash() != SOURCE_HASH):
        return native_class, kwargs
    actual = [(name, tuple(value.shape), tuple(value.stride()), str(value.dtype), bool(value.requires_grad)) for name, value in model.named_parameters()]
    layout_hash = hashlib.sha256(repr(actual).encode()).hexdigest()
    if layout_hash != LAYOUT_SHA or any(type(p) is not torch.nn.Parameter or not p.is_contiguous() or p.is_neg() or p.is_conj() or p._is_view() for p in model.parameters()):
        return native_class, kwargs
    # Existing ExactForeachAdamW preflights every actual warm p/g/M/V storage,
    # CPU step, alias, group and mode before mutation; cold state stays native.
    return ExactForeachAdamW, {**kwargs, "exact_enabled": True}
