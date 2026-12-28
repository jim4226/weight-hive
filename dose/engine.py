"""Match the size of the weight change and let observed targets guide its use."""

from __future__ import annotations

import numpy as np
import torch

from articles import adapt, features
from blind import engine as one
from shelf import engine as earlier, place
from shelf.study import RULES

STEP = earlier.STEP
STRONG = 0.01
CUTOFF = RULES["weights"]["thresholds"]["activation"]


def scales(dense):
    """Frobenius norm of each update and of the sum, computed before installation."""
    if dense.ndim != 3 or dense.size(0) != 4 or not torch.isfinite(dense).all():
        raise ValueError("Need four finite update matrices")
    each = torch.linalg.vector_norm(dense, dim=(-2, -1), dtype=torch.float64)
    total = torch.linalg.vector_norm(dense.sum(0), dtype=torch.float64)
    if min(float(each.min()), float(total)) <= 0:
        raise ValueError("Cannot rescale a zero update")
    target = each.mean()
    return target / each, target / total


def lagged_weights(costs):
    """Exponentiate *previous* outcomes under a uniform initial prior.

    Each fresh row starts at prediction zero with a separate running total.
    """
    if costs.ndim != 3 or costs.size(-1) < 2 or not torch.isfinite(costs).all():
        raise ValueError("Expected a finite request x position x action array")
    prior = torch.zeros_like(costs, dtype=torch.float64)
    prior[:, 1:] = torch.cumsum(costs[:, :-1].double(), dim=1)
    return torch.softmax(-prior, dim=-1)


def mixing(weights, global_effect, tool_effect):
    if weights.shape != (*global_effect.shape[:2], 3) or global_effect.shape != tool_effect.shape:
        raise ValueError("Expected three actions for each residual")
    w = weights.to(dtype=global_effect.dtype)
    return w[:, :, 1:2] * global_effect + w[:, :, 2:3] * tool_effect


def _record(pred, y):
    base = pred["leave"][1] == y
    result = {}
    for name, (loss, winner) in pred.items():
        if not torch.isfinite(loss).all() or loss.shape != y.shape or winner.shape != y.shape:
            raise ValueError("Invalid evaluation output")
        hit = winner == y
        result[name] = [
            float(loss.sum()),
            int(hit.sum()),
            int((hit & ~base).sum()),
            int((~hit & base).sum()),
        ]
    return result


@torch.inference_mode()
def measure(rt, vocab, group, seed):
    support, queries, owners = earlier.split(group, np.random.default_rng(seed))
    updates, profiles = earlier.learn(rt, vocab, support)
    dense = updates.dense(STEP)
    local_scale, global_scale = scales(dense)
    ref = torch.linalg.vector_norm(dense, dim=(-2, -1), dtype=torch.float64).mean()
    shared = dense.sum(0) * global_scale.to(dense.dtype)
    norms = torch.linalg.vector_norm(
        dense * local_scale.to(dense.dtype)[:, None, None], dim=(-2, -1), dtype=torch.float64
    )
    discrepancy = max(
        float((norms / ref - 1).abs().max()),
        float(abs(torch.linalg.vector_norm(shared, dtype=torch.float64) / ref - 1)),
    )
    if discrepancy > 1e-5:
        raise ArithmeticError("Norm mismatch")
    del shared, dense
    # Use exactly 32 tokens for both selectors, detached from their future.
    sim = earlier.inspect_prefix(rt, queries[:, :32].copy(), profiles)[0]
    nearest = place.routes(sim, -1)
    gated = place.routes(sim, CUTOFF)
    indexes = [int(bit).bit_length() - 1 for bit in nearest]
    gate = torch.tensor(gated != 0, device=rt.dev)[:, None, None]
    ids, r, z = earlier._take(rt, queries)
    y = vocab.indices(ids[:, one.VISIBLE :])
    r = r[:, one.TAIL]
    proposals = updates.proposals(z[:, one.TAIL])
    picked = proposals[torch.arange(12, device=rt.dev), indexes]
    total = proposals.sum(dim=1)
    del proposals
    small = STEP * picked
    raw = STEP * total
    same_tool = small * local_scale.to(r.dtype)[indexes, None, None]
    same_write = raw * global_scale.to(r.dtype)
    large = STRONG * picked
    rt.pace()
    pred = {}

    def add(key, effect):
        pred[key] = adapt.measures(r + effect, y, vocab)
        if len(pred) % 2 == 0:
            rt.pace()

    add("leave", 0.0)
    add("sum", raw)
    add("average", raw / 4)
    add("gated", gate * small)
    add("nearest", small)
    add("write", same_write)
    add("call", same_tool)
    add("bigger_write", same_write * (STRONG / STEP))
    add("bigger_call", same_tool * (STRONG / STEP))
    add("large", large)
    # A single future request can use only its own earlier observed transitions.
    # Compute all candidate paths under teacher forcing and then lag by one.
    options = ("leave", "write", "call")
    loss = torch.stack([pred[k][0] for k in options], dim=-1)
    weight = lagged_weights(loss)
    hard = weight.argmax(-1)
    votes = torch.nn.functional.one_hot(hard, 3)
    add("choose", mixing(votes, same_write, same_tool))
    add("blend", mixing(weight, same_write, same_tool))
    add("fixed", (same_write + same_tool) / 3)
    pair = lagged_weights(torch.stack((pred["leave"][0], pred["large"][0]), dim=-1))
    add("shrink", large * pair[:, :, 1:].to(r.dtype))
    add("half", large / 2)
    # Read one source using the very same nearest choice. No multi-source probe.
    read = []
    for start in range(0, 12, 4):
        histories = one.tokens(support[indexes[start : start + 4]].reshape(4, 256), rt.dev, 256)
        packed = torch.cat((histories, ids[start : start + 4]), dim=1)
        hidden, _ = features.extract(rt.core, packed, keys=False)
        read.append(hidden[:, -97:-1])
        rt.pace()
    pred["read"] = adapt.measures(torch.cat(read), y, vocab)
    result = []
    for i in range(12):
        result.append(
            dict(
                owner=int(owners[i]),
                nearest=int(nearest[i]),
                gated=int(gated[i]),
                actions=torch.bincount(hard[i], minlength=3).tolist(),
                transitions=int((hard[i, 1:] != hard[i, :-1]).sum()),
                weight=weight[i].mean(0).tolist(),
                large_fraction=float(pair[i, :, 1].mean()),
                metrics=_record({k: (a[i], b[i]) for k, (a, b) in pred.items()}, y[i]),
            )
        )
    if not rt.restored():
        raise RuntimeError("Checkpoint changed")
    rt.pace()
    return dict(
        target_norm=float(ref),
        rescale=float(global_scale),
        expert_scales=local_scale.tolist(),
        relative_error=discrepancy,
        rows=result,
    )
