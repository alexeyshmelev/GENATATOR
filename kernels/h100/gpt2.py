"""Small FP32 kernels used only during static GPT-2 generation capture."""

import ctypes
from functools import cache
from types import MethodType

import torch

from .native import library


@cache
def _function(name, count):
    fn = getattr(library("gpt2.cu"), name)
    fn.argtypes = [ctypes.c_void_p] * count + [ctypes.c_size_t]
    fn.restype = ctypes.c_int
    return fn


def _launch(name, *tensors):
    fn = _function(name, len(tensors))
    status = fn(*(x.data_ptr() for x in tensors), torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"GPT-2 {name} failed with CUDA status {status}")


def _act(self, x):
    if (x.is_cuda and x.dtype == torch.float32 and x.shape == (1, 1, 1024)
            and x.is_contiguous() and not torch.is_grad_enabled() and not self.training):
        with torch.cuda.device(x.device):
            result = torch.empty_like(x)
            _launch("activate", x, result)
        return result
    return self._h100_native_act(x)


def install(head):
    from transformers.activations import NewGELUActivation

    for block in head.decoder.h:
        act = block.mlp.act
        if type(act) is NewGELUActivation and not hasattr(act, "_h100_native_act"):
            act._h100_native_act = act.forward
            act.forward = MethodType(_act, act)


def supports(plan):
    head = plan.head
    labels, positions = head.label_embedding.weight, head.decoder.wpe.weight
    return (
        plan.length <= plan.context <= 8192
        and head.add_encoder_to_decoder_input
        and not torch.is_autocast_enabled()
        and head.classifier.out_features == 2
        and plan.encoder.shape == (1, plan.length, 256)
        and labels.shape == (2, 256)
        and positions.shape == (plan.context, 256)
        and all(x.is_contiguous() and x.dtype == torch.float32 and x.device == plan.encoder.device
                for x in (labels, positions, plan.encoder, plan.output, plan.mask))
    )


def append(plan):
    head = plan.head
    hidden = plan.encoder.new_empty((1, 1, 256))
    _launch("prepare", head.label_embedding.weight, head.decoder.wpe.weight, plan.encoder,
            plan.previous, plan.pos, plan.mask, hidden)
    for block in head.decoder.h:
        hidden = block(
            hidden, past_key_values=plan.cache, cache_position=plan.pos,
            attention_mask=plan.mask, encoder_hidden_states=plan.encoder[:, :plan.span],
            use_cache=True,
        )[0]
    logits = head.classifier(head.decoder.ln_f(hidden))
    _launch("record_logits", logits.contiguous(), plan.output, plan.pos, plan.previous)
