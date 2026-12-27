"""Write low-rank feedback into the last projection, or call it only on one stream."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from .features import positions


@dataclass
class Updates:
    # O owners, S historical tokens, D projection input and H residual
    key: torch.Tensor  # [O,S,D]
    value: torch.Tensor  # [O,S,H]

    def dense(self, strength):
        return strength * (self.value.transpose(1, 2) @ self.key)

    def proposals(self, future):
        """Effects on each article of each owner's pending edit. [article,owner,P,H]"""
        weights = future[:, None] @ self.key.transpose(1, 2)[None]
        return weights @ self.value[None]


def memory(inputs, residuals, gradient, kind="unit"):
    """Each example suggests a rank-one change using observed next tokens."""
    if (
        inputs.ndim != 3
        or residuals.ndim != 3
        or inputs.shape[:2] != residuals.shape[:2]
        or residuals.shape != gradient.shape
        or not inputs.numel()
    ):
        raise ValueError("Expected aligned past observations")
    scale = residuals.norm(dim=-1, keepdim=True)
    unit = normalize(inputs, dim=-1)
    norm = inputs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    if kind == "unit":
        key = unit
        value = normalize(gradient, dim=-1) * (scale / norm)
    elif kind == "center":
        # Drop one shared input direction, computed separately per history.
        axis = normalize(unit.mean(dim=1, keepdim=True), dim=-1)
        key = unit - (unit * axis).sum(dim=-1, keepdim=True) * axis
        value = normalize(gradient, dim=-1) * (scale / norm)
    elif kind == "raw":
        # Match the typical size of an individual normalized update but keep
        # the relative size of raw gradient outer products within each history.
        typical = (scale / norm).median(dim=1, keepdim=True).values
        weight = norm * gradient.norm(dim=-1, keepdim=True)
        key = inputs
        value = gradient * typical / weight.median(dim=1, keepdim=True).values.clamp_min(1e-8)
    else:
        raise ValueError("Unknown weight rule")
    return Updates(key, value)


def own(delta):
    if delta.ndim != 4 or delta.size(0) != delta.size(1):
        raise ValueError("Require one proposal per article")
    return delta.diagonal(dim1=0, dim2=1).movedim(-1, 0)


def history(arr, block):
    """All completed blocks only. Never expose a future block to the update."""
    if not 0 < block < arr.shape[1]:
        raise ValueError("Need completed blocks and a new one")
    return arr[:, :block].flatten(1, 2)


def at(features, g, block, kind):
    return memory(
        history(features.inputs, block), history(features.residual, block), history(g, block), kind
    )


def cache_mass(x, y, past, targets, beta):
    """Probability assigned to the observed label by a local continuous cache."""
    similarities = normalize(x, dim=-1) @ normalize(past, dim=-1).transpose(-2, -1)
    weights = torch.softmax(beta * similarities, dim=-1)
    matches = y.unsqueeze(-1) == targets.unsqueeze(-2)
    return (weights.double() * matches).sum(-1)


def measures(r, y, vocab, *, extra=None, max_tokens=192):
    """Next-token negative log probability and winner. Full vocabulary.

    Optional extra=(keys, empirical probabilities or weights, mixing mass)
    implements the full distribution for interpolating a local token cache.
    """
    from .features import normalize as rms

    flat = positions(r)
    target = y.reshape(-1)
    if len(flat) != len(target) or not len(flat):
        raise ValueError("Inconsistent token shapes")
    losses = []
    tops = []
    for i in range(0, len(flat), max_tokens):
        sl = slice(i, i + max_tokens)
        logits = rms(flat[sl], vocab.eps) @ vocab.table.T
        logp = torch.log_softmax(logits, dim=1)
        if extra is not None:
            keys, weights, mass = extra
            if not 0 <= mass < 1:
                raise ValueError("Invalid interpolation")
            # All weights use the *previous* text. Do not scatter the query label.
            mix = logp.exp().mul_(1 - mass)
            # Accumulate repeats in fixed order before assigning to unique columns.
            for stream in range(len(keys)):
                begin = max(0, stream * y.size(1) - i)
                end = min(len(mix), (stream + 1) * y.size(1) - i)
                if begin >= end:
                    continue
                w = weights[stream, i + begin - stream * y.size(1) : i + end - stream * y.size(1)]
                ids, idx = torch.unique(keys[stream], return_inverse=True, sorted=True)
                add = w @ torch.nn.functional.one_hot(idx, len(ids)).to(w.dtype)
                mix[begin:end, ids] += mass * add
            values = mix.gather(1, target[sl, None]).flatten().double()
            losses.append(-values.log())
            tops.append(mix.argmax(1))
        else:
            losses.append(-logp.gather(1, target[sl, None]).flatten().double())
            tops.append(logp.argmax(1))
    loss = torch.cat(losses).reshape(y.shape)
    winners = torch.cat(tops).reshape(y.shape)
    if not torch.isfinite(loss).all():
        raise ArithmeticError("Nonfinite next-token loss")
    return loss, winners
