"""Observable routing signals and exact probability interpolation on the sparse cache support."""

from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from .features import normalize as rms

BETA = 32.0
COLUMNS = (
    "confidence",
    "gap",
    "entropy",
    "cosine",
    "gap_cosine",
    "mass_first",
    "memory_peak",
    "memory_entropy",
    "agreement",
    "overlap",
    "match_peak",
    "context",
    "residual_length",
    "input_length",
)


@dataclass
class Record:
    ids: torch.Tensor
    weight: torch.Tensor
    earlier: torch.Tensor
    top: torch.Tensor
    peak: torch.Tensor
    signals: torch.Tensor
    memory: torch.Tensor
    loss: torch.Tensor


def pooled(targets, weights):
    """One row per unique historical token ID, with repeated mass consolidated."""
    ids, index = torch.unique(targets, sorted=True, return_inverse=True)
    totals = weights @ torch.nn.functional.one_hot(index, len(ids)).to(weights.dtype)
    return ids, totals


def entropy(p):
    return -torch.special.xlogy(p, p).sum(dim=1)


def observe(r, z, previous, observed, vocab, targets, beta=BETA, delta=None):
    """Construct all routing features before consulting the target under prediction."""
    if len(previous) != len(observed) or r.ndim != 2 or len(previous) < 2:
        raise ValueError("Missing article context")
    affinity = normalize(r, dim=1) @ normalize(previous, dim=1).T
    # Accumulate repeated token probabilities in float64. A float32 partition
    # of mass can otherwise overshoot 1 by an ulp for concentrated caches.
    weights = torch.softmax((beta * affinity).double(), dim=-1)
    ids, local = pooled(observed, weights)
    logits = rms(r if delta is None else r + delta, vocab.eps) @ vocab.table.T
    logp = torch.log_softmax(logits, dim=-1)
    peak, idx = logp.max(1)
    confidence = peak.exp()
    sorted_best = logp.topk(2, dim=1).values
    nearest = affinity.topk(2, dim=1).values
    # All IDs come from the past. Every feature can be computed at prediction time.
    prev = logp[:, ids].double().exp()
    if not torch.isfinite(local).all() or (local.sum(1) - 1).abs().max() > 1e-11:
        raise ArithmeticError("Memory probabilities failed normalization")
    local = local / local.sum(dim=1, keepdim=True)
    memory_peak, mem = local.max(1)
    match = idx[:, None] == ids[None, :]
    signals = torch.stack(
        (
            confidence,
            sorted_best[:, 0] - sorted_best[:, 1],
            entropy(logp.exp()),
            nearest[:, 0],
            nearest[:, 0] - nearest[:, 1],
            (local * match).sum(1),
            memory_peak,
            entropy(local),
            (ids[mem] == idx).double(),
            (local * prev).sum(1),
            logp.gather(1, ids[mem, None]).squeeze(1),
            torch.full_like(peak, float(len(previous))),
            r.norm(dim=1).log(),
            z.norm(dim=1).log(),
        ),
        dim=1,
    )
    if signals.size(1) != len(COLUMNS) or not torch.isfinite(signals).all():
        raise ArithmeticError("Invalid observable features")
    loss = -logp.gather(1, targets[:, None]).squeeze(1).double()
    mass = (local * (targets[:, None] == ids[None, :])).sum(1).clamp(0, 1)
    return Record(ids, local, prev, idx, peak.double(), signals, mass, loss)


def blend(rec, amount):
    """Return the true-label loss and top label. All cache mass is on seen tokens."""
    a = torch.as_tensor(amount, device=rec.peak.device, dtype=torch.float64).expand_as(rec.peak)
    if not ((a >= 0) & (a < 1)).all():
        raise ValueError("Invalid memory weight")
    loss = -torch.logaddexp(-rec.loss + torch.log1p(-a), rec.memory.log() + a.log())
    historic = (1 - a[:, None]) * rec.earlier + a[:, None] * rec.weight
    value, idx = historic.max(1)
    option = rec.ids[idx]
    threshold = rec.peak.exp() * (1 - a)
    moved = (value > threshold) | ((value == threshold) & (option < rec.top))
    if not torch.isfinite(loss).all():
        raise ArithmeticError("Nonfinite cache mixture")
    return loss, torch.where(moved, option, rec.top)


def collect(feat, block, vocab, delta=None):
    if not 0 < block < feat.residual.size(1):
        raise ValueError("No completed history")
    raw = feat.residual[:, block]
    return [
        observe(
            raw[i],
            feat.inputs[i, block],
            feat.residual[i, :block].flatten(0, 1),
            feat.target[i, :block].flatten(),
            vocab,
            feat.target[i, block],
            delta=None if delta is None else delta[i],
        )
        for i in range(len(raw))
    ]


def mix(records, amount):
    def entry(i):
        return amount if isinstance(amount, (float, int)) else amount[i]

    results = [blend(rec, entry(i)) for i, rec in enumerate(records)]
    return tuple(torch.stack(col) for col in zip(*results))
