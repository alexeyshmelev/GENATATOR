"""Opt-in Hopper bindings for the GENATATOR model factory."""

from functools import wraps

import torch

from .amt import install_amt
from .backbone import install_backbone
from .decoder import install_decoder
from .graph import install_graph


def profile(config, task):
    family = config["family"]
    if config.get("backbone_kind") != "moderngena" or family == "rmt" or "rmt" in config:
        raise ValueError("The H100 binding supports plain and AMT ModernGENA models only")
    if task == "joint":
        return config["encoder"], config["variant"]
    encoder = "amt" if family == "amt" or (family == "gpt" and "amt" in config) else "plain"
    if family == "gpt":
        return encoder, config["gpt"].get("decoder_type", "t5gemma")
    if family == "unet" or config.get("use_unet"):
        return encoder, task + "_unet"
    return encoder, task


def accelerate(model, config, task):
    """Attach the profile to this instance without changing its parameter names."""
    if hasattr(model, "_h100_profile"):
        return model
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("model.speed_decorator=h100 requires a CUDA SM90 GPU")
    encoder, head = profile(config, task)
    # The graph contains native MLP operations. Nested TorchDynamo tracing
    # would change capture and dropout behavior.
    for block in model.modules():
        if type(block).__name__ == "ModernBertModel":
            block.config.reference_compile = False
    install_backbone(model)
    if encoder == "amt":
        install_amt(model)
    # Right-padding the prefix decoder can change a BF16 beam score.
    # Keep the original variable history on plain prefix models.
    if head in ("gpt2", "t5gemma", "bos_decoder") or (head == "prefix_decoder" and encoder == "amt"):
        install_decoder(model)
    install_graph(model, config.get("unet_chunk_size", 8192))
    from .training import install_training

    install_training(model, task == "joint")
    model._h100_profile = (encoder, head)
    # Keep the caller's optimizer backend. Forcing fused AdamW can
    # perturb weights even with identical gradients and RNG.
    return model


def h100(*, config, task):
    """Decorate a model constructor or factory for one known configuration."""

    def decorate(factory):
        @wraps(factory)
        def create(*args, **kwargs):
            return accelerate(factory(*args, **kwargs), config, task)

        return create

    return decorate
