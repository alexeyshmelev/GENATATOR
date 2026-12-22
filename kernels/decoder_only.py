"""Training kernels for the standalone DNA decoder. The state dict is unchanged."""

from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _offset_ce(scores, labels, sums, counts, grad, scale, length,
               K: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    # One program covers several positions from one transcript, never its neighbor.
    batch = tl.program_id(0)
    block = tl.program_id(1)
    pair = block * BLOCK + tl.arange(0, BLOCK)
    pos = pair // K + pair % K
    target = tl.load(labels + batch * length + pos, mask=pos < length, other=-100)
    valid = (target != -100) & (pair < length * K)
    base = 2 * (batch * length * K + pair)
    a = tl.load(scores + base, mask=valid, other=0).to(tl.float32)
    b = tl.load(scores + base + 1, mask=valid, other=0).to(tl.float32)
    top = tl.maximum(a, b)
    ea = tl.exp(a - top)
    eb = tl.exp(b - top)
    if BACKWARD:
        weight = tl.load(scale + batch)
        da = (ea / (ea + eb) - (target == 0).to(tl.float32)) * weight
        db = (eb / (ea + eb) - (target == 1).to(tl.float32)) * weight
        tl.store(grad + base, tl.where(valid, da, 0.), mask=pair < length * K)
        tl.store(grad + base + 1, tl.where(valid, db, 0.), mask=pair < length * K)
    else:
        error = tl.log(ea + eb) + (top - tl.where(target == 1, b, a))
        out = batch * tl.num_programs(1) + block
        tl.store(sums + out, tl.sum(tl.where(valid, error, 0.), 0))
        tl.store(counts + out, tl.sum(valid.to(tl.int32), 0))


class _OffsetLoss(torch.autograd.Function):
    """Gather shifted targets inside each block instead of materializing B x L x K."""

    @staticmethod
    def forward(ctx, scores, labels):
        batch, length, k, _ = scores.shape
        grid = (batch, triton.cdiv(length * k, 512))
        sums = torch.empty(grid, device=scores.device, dtype=torch.float32)
        counts = torch.empty_like(sums, dtype=torch.int32)
        _offset_ce[grid](scores, labels, sums, counts, None, None, length, k, 512, False)
        totals = counts.sum(1)
        ctx.save_for_backward(scores, labels, totals)
        return (sums.sum(1) / totals).mean()

    @staticmethod
    def backward(ctx, upstream):
        scores, labels, totals = ctx.saved_tensors
        batch, length, k, _ = scores.shape
        scale = (upstream / batch) / totals
        grad = torch.empty_like(scores)
        grid = (batch, triton.cdiv(length * k, 512))
        _offset_ce[grid](scores, labels, None, None, grad, scale, length, k, 512, True)
        return grad, None


def _one_key(self, hidden_states, encoder_hidden_states, **kwargs):
    # With one unmasked key the softmax is exactly 1 for every query.
    values = self.o_proj(self.v_proj(encoder_hidden_states))
    return values.expand_as(hidden_states), None


def accelerate(model):
    if model.decoder.config.attention_dropout or model.decoder.config.dropout_rate:
        raise ValueError("Optimized decoder training requires zero dropout")
    for layer in model.decoder.layers:
        layer.cross_attn.forward = MethodType(_one_key, layer.cross_attn)
    model.loss_fn = _OffsetLoss.apply
    return model
