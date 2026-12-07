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


class JointGradients:
    """Normalize active losses globally and preserve ordinary head gradients."""

    def __init__(self, model, objectives, *, enabled):
        self.shared_ids = {id(parameter) for parameter in model.encoder.parameters()}
        self.parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
        self.shared = tuple(index for index, parameter in enumerate(self.parameters) if id(parameter) in self.shared_ids)
        self.objectives = tuple(objectives)
        self.enabled = enabled
        self.gradients = {}
        self.counts = Counter()
        self.loss_totals = Counter()

    def add(self, losses):
        for index, (task, loss) in enumerate(losses.items()):
            if task not in self.objectives or not bool(torch.isfinite(loss)):
                raise ValueError(f"Unknown objective or nonfinite loss for {task}")
            entries = self.gradients.setdefault(task, {})
            gradients = torch.autograd.grad(loss, self.parameters, allow_unused=True, retain_graph=index + 1 < len(losses))
            for position, value in enumerate(gradients):
                if value is not None:
                    value = value.detach().float()
                    if position in entries:
                        entries[position].add_(value)
                    else:
                        entries[position] = value
            self.counts[task] += 1
            self.loss_totals[task] += float(loss.detach())

    def apply(self):
        device = self.parameters[0].device
        distributed = dist.is_initialized()
        totals = torch.tensor(
            [(self.counts[task], self.loss_totals[task]) for task in self.objectives],
            dtype=torch.float64, device=device,
        )
        if distributed:
            dist.all_reduce(totals)
        active = []
        log = {}
        for task, (count, value) in zip(self.objectives, totals.tolist(), strict=True):
            if count == 0:
                continue
            active.append(task)
            log[f"loss/{task}"] = value / count
            gradients = self.gradients.setdefault(task, {})
            if distributed:
                used = torch.zeros(len(self.parameters), dtype=torch.int32, device=device)
                used[list(gradients)] = 1
                dist.all_reduce(used, op=dist.ReduceOp.MAX)
                for index in used.nonzero().flatten().tolist():
                    if index not in gradients:
                        gradients[index] = torch.zeros_like(self.parameters[index], dtype=torch.float32)
                    dist.all_reduce(gradients[index])
            for value in gradients.values():
                value.div_(count)
        if not active:
            raise ValueError("Joint update has no supervised objectives on any rank")

        scales = dict.fromkeys(active, 1.0)
        if self.enabled:
            gram = torch.zeros((len(active), len(active)), device=device)
            for index in self.shared:
                members = [(i, self.gradients[task][index].reshape(-1)) for i, task in enumerate(active) if index in self.gradients[task]]
                if members:
                    indices, vectors = zip(*members, strict=True)
                    selected = torch.tensor(indices, device=device)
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

        for index, parameter in enumerate(self.parameters):
            combined = None
            for task in active:
                value = self.gradients[task].get(index)
                if value is None:
                    continue
                scale = scales[task] if id(parameter) in self.shared_ids else 1.0
                if combined is None:
                    combined = value.mul(scale)
                else:
                    combined.add_(value, alpha=scale)
            parameter.grad = None if combined is None else combined.to(parameter.dtype)
        return log
