"""Per-objective gradients with Nash bargaining on the encoder only."""

from collections import Counter
import logging

import numpy as np
import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)


def nash_weights(gram, *, iterations=50, tolerance=1e-6):
    """Solve (G alpha)_i = 1 / alpha_i with positive alpha.

    This is the Nash-MTL bargaining equation of Navon et al. (ICML 2022).
    The solver uses Newton steps on its convex potential
    0.5 * alpha.T @ G @ alpha - sum(log(alpha)).
    """
    factor = np.linalg.norm(gram)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Nash-MTL requires a finite nonzero gradient Gram matrix")
    normalized = gram / factor
    alpha = 1 / np.sqrt(np.diag(normalized))
    for _ in range(iterations):
        reciprocal = 1 / alpha
        mismatch = normalized @ alpha - reciprocal
        if np.max(np.abs(mismatch * alpha)) <= tolerance:
            return alpha / np.sqrt(factor)
        hessian = normalized + np.diag(reciprocal**2)
        direction = np.linalg.solve(hessian, mismatch)
        scale = 1.0
        objective = 0.5 * alpha @ normalized @ alpha - np.log(alpha).sum()
        for _ in range(60):
            proposal = alpha - scale * direction
            if np.all(proposal > 0) and np.max(proposal) < 1e10:
                value = 0.5 * proposal @ normalized @ proposal - np.log(proposal).sum()
                if value <= objective - 1e-4 * scale * mismatch @ direction:
                    break
            scale *= 0.5
        else:
            raise ArithmeticError("No descent step for the Nash-MTL potential")
        alpha = proposal
    raise ArithmeticError("Nash-MTL bargaining equation did not converge")


def _sum_across_ranks(parameters, gradients):
    """Sum sparse task participation without giving globally unused weights a gradient."""
    if not dist.is_initialized():
        return
    used = torch.zeros(len(parameters), dtype=torch.int32, device=parameters[0].device)
    used[list(gradients)] = 1
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for index in used.nonzero().flatten().tolist():
        # Autograd may return a strided view. Every rank must reduce the
        # same logical elements in the same order, including absent tasks.
        value = gradients.get(index)
        if value is None:
            value = torch.zeros_like(parameters[index], dtype=torch.float32, memory_format=torch.contiguous_format)
        gradients[index] = value.contiguous()
        dist.all_reduce(gradients[index])


class JointGradients:
    """One global mean per task. Only Nash needs separate encoder gradients."""

    def __init__(self, model, task_sets, *, enabled):
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.device = self.parameters[0].device
        self.enabled = enabled
        encoder = set(model.encoder.parameters())
        self.shared = {i for i, p in enumerate(self.parameters) if p in encoder}
        counts = Counter(task for tasks in task_sets for task in tasks)
        totals = torch.tensor([counts[t] for t in model.objectives], device=self.device)
        if dist.is_initialized():
            dist.all_reduce(totals)
        self.counts = {t: n for t, n in zip(model.objectives, totals.tolist(), strict=True) if n}
        if not self.counts:
            raise ValueError("Joint update has no supervised objectives on any rank")
        self.loss_totals = Counter()
        self.gradients = {task: {} for task in self.counts} if enabled else {}

    def add(self, losses):
        for task, loss in losses.items():
            if task not in self.counts or not bool(torch.isfinite(loss)):
                raise ValueError(f"Unknown objective or nonfinite loss for {task}")
            self.loss_totals[task] += float(loss.detach())
        if not self.enabled:
            # Counts span all microbatches and ranks. The later reduction is a sum.
            if losses:
                sum(loss / self.counts[task] for task, loss in losses.items()).backward()
            return

        for index, (task, loss) in enumerate(losses.items()):
            # A separate call scope releases the temporary tuple before the next backward.
            self._add_task(task, loss, retain_graph=index + 1 < len(losses))

    def _add_task(self, task, loss, *, retain_graph):
        gradients = torch.autograd.grad(loss, self.parameters, allow_unused=True, retain_graph=retain_graph)
        for index, value in enumerate(gradients):
            if value is None:
                continue
            value = value.detach().float()
            if index in self.shared:
                entries = self.gradients[task]
                if index in entries:
                    entries[index].add_(value)
                else:
                    entries[index] = value
            else:
                parameter = self.parameters[index]
                if parameter.grad is None:
                    parameter.grad = value.div(self.counts[task])
                else:
                    parameter.grad.add_(value, alpha=1 / self.counts[task])

    def apply(self):
        totals = torch.tensor([self.loss_totals[t] for t in self.counts], dtype=torch.float64, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(totals)
        log = {f"loss/{t}": v / self.counts[t] for t, v in zip(self.counts, totals.tolist(), strict=True)}
        ordinary = {i: p.grad for i, p in enumerate(self.parameters) if p.grad is not None}
        _sum_across_ranks(self.parameters, ordinary)
        for index, value in ordinary.items():
            self.parameters[index].grad = value

        if self.enabled:
            for task, gradients in self.gradients.items():
                _sum_across_ranks(self.parameters, gradients)
                for value in gradients.values():
                    value.div_(self.counts[task])
            self._combine_encoder(log)
        return log

    def _combine_encoder(self, log):
        active = list(self.counts)
        scales = dict.fromkeys(active, 1.0)
        gram = torch.zeros((len(active), len(active)), device=self.device)
        for index in sorted(self.shared):
            members = [(i, self.gradients[task][index].reshape(-1)) for i, task in enumerate(active) if index in self.gradients[task]]
            if members:
                indices, vectors = zip(*members, strict=True)
                selected = torch.tensor(indices, device=self.device)
                rows = torch.stack(vectors)
                gram[selected[:, None], selected] += rows @ rows.T
        gram = gram.double().cpu().numpy()
        used = np.flatnonzero(np.diag(gram) > 0)
        for task, norm_squared in zip(active, np.diag(gram), strict=True):
            log[f"encoder_grad_norm/{task}"] = float(np.sqrt(norm_squared))
        if used.size:
            try:
                weights = nash_weights(gram[np.ix_(used, used)])
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                logger.warning("Nash bargaining unavailable for %s. Using ordinary encoder gradients for this update. %s", active, error)
                log["nash/fallback"] = 1.0
            else:
                for index, weight in zip(used, weights, strict=True):
                    scales[active[index]] = float(weight)
            log.update({f"encoder_scale/{task}": scale for task, scale in scales.items()})

        for index in self.shared:
            combined = None
            for task in active:
                value = self.gradients[task].pop(index, None)
                if value is None:
                    continue
                if combined is None:
                    combined = value.mul(scales[task])
                else:
                    combined.add_(value, alpha=scales[task])
            self.parameters[index].grad = combined
