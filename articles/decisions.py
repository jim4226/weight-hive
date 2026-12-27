"""Run causal policies against the same observed continuations."""

from __future__ import annotations

import numpy as np
import torch
from . import features, signal, adapt, fit

ACTIONS = ("leave", "local", "shared")
POLICIES = (
    *ACTIONS,
    "shared_loud",
    "neighbor",
    "race",
    "signal",
    "memory",
    "mixed",
    "tuned_memory",
    "tuned_mixed",
    "retain",
    "retain_edit",
    "retain_memory",
)


def choose(history):
    """One decision for the group, made from *earlier* observed losses."""
    a = np.asarray(history, dtype=float)
    if a.ndim != 2 or not len(a) or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("A nonempty decision history is required")
    return int(a.sum(0).argmin())


def gather(records, key):
    return torch.stack([getattr(rec, key) for rec in records])


def select(actions, options):
    """Gather one counterfactual per target. No scoring takes place here."""
    if actions.dtype != torch.int64 or not ((actions >= 0) & (actions < len(options))).all():
        raise ValueError("Invalid action index")
    return tuple(
        torch.stack(items, dim=-1).gather(-1, actions[..., None]).squeeze(-1)
        for items in zip(*options)
    )


def frozen(plan, observations):
    # Routing sees only features available before the next token. It can
    # compare candidate directions without evaluating their output scores.
    a = gather(observations, "signals")
    act, mass = fit.predict(plan["model"], a.flatten(0, 1).cpu().numpy())
    out = [torch.as_tensor(x, device=a.device).view(a.shape[:2]) for x in (act, mass)]
    return out[0].long(), out[1].double()


def one_turn(small, long, sg, lg, vocab, b, past, plan, pace):
    decision = choose(past) if b >= 2 else None
    r, z = small.residual[:, b], small.inputs[:, b]
    offer = adapt.at(small, sg, b, "center").proposals(z)
    local = adapt.own(offer)
    shared = offer.sum(1)
    outputs = {}
    if decision is not None:
        base = signal.collect(small, b, vocab)
        mask, prob = frozen(plan, base)
        outputs["leave"] = gather(base, "loss"), gather(base, "top")
    else:
        outputs["leave"] = adapt.measures(r, small.target[:, b], vocab)
    outputs["local"] = adapt.measures(r + 0.01 * local, small.target[:, b], vocab)
    outputs["shared"] = adapt.measures(r + 0.003 * shared, small.target[:, b], vocab)
    current = [float(outputs[k][0].mean()) for k in ACTIONS]
    if decision is None:
        return current, None, None
    pace()
    outputs["race"] = outputs[ACTIONS[decision]]
    outputs["signal"] = select(mask, [outputs[k] for k in ACTIONS])
    # A same-size shared update and an intentionally wrong tool.
    outputs["shared_loud"] = adapt.measures(r + 0.01 * shared, small.target[:, b], vocab)
    wrong = adapt.own(offer.roll(-1, dims=1))
    outputs["neighbor"] = adapt.measures(r + 0.01 * wrong, small.target[:, b], vocab)
    # No change to retrieval keys when combining the cache with an edit.
    blended = signal.collect(small, b, vocab, delta=0.003 * local)
    outputs["memory"] = signal.mix(base, 0.1)
    outputs["tuned_memory"] = signal.mix(base, prob)
    outputs["mixed"] = signal.mix(blended, 0.1)
    outputs["tuned_mixed"] = signal.mix(blended, prob)
    pace()
    kept = signal.collect(long, b, vocab)
    outputs["retain"] = gather(kept, "loss"), gather(kept, "top")
    d = adapt.own(adapt.at(long, lg, b, "center").proposals(long.inputs[:, b]))
    outputs["retain_edit"] = adapt.measures(
        long.residual[:, b] + plan["long_update"] * d, long.target[:, b], vocab
    )
    outputs["retain_memory"] = signal.mix(kept, plan["long_cache"])
    if set(outputs) != set(POLICIES):
        raise AssertionError("Missing method")
    prices = dict(
        race=decision,
        signal=torch.bincount(mask.flatten(), minlength=3).tolist(),
        mass=float(prob.sum()),
    )
    return current, outputs, prices


def analyze(blocks, engine, vocab, plan):
    small, long = features.capture(engine, blocks, vocab, paired=True)
    sg = features.gradients(small, vocab)
    engine.pace()
    lg = features.gradients(long, vocab)
    return summarize(small, long, sg, lg, vocab, plan, engine.pace)


def summarize(small, long, sg, lg, vocab, plan, pace):
    history = []
    turns = []
    for b in (1, 2, 3):
        costs, outputs, prices = one_turn(small, long, sg, lg, vocab, b, history, plan, pace)
        history.append(costs)
        if b == 1:
            continue
        truth = small.target[:, b]
        metrics = {}
        ok = outputs["leave"][1] == truth
        for key, (loss, top) in outputs.items():
            if not torch.isfinite(loss).all() or loss.shape != truth.shape:
                raise ArithmeticError("Outcome not finite or incomplete")
            good = top == truth
            metrics[key] = [
                float(loss.sum()),
                int(good.sum()),
                int((good & ~ok).sum()),
                int((~good & ok).sum()),
            ]
        turns.append(dict(counts=prices, methods=metrics))
    # Aggregate only. No text, individual article results or token IDs leave the loop.
    return dict(history=history[0], turns=turns)
