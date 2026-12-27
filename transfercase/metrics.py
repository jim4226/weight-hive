"""Aggregate paired scores. Predictions and requests stay out of the public results."""

from __future__ import annotations

import numpy as np

from .data import BOTS
from .policy import N, accuracy

METHODS = ("base", "shared", "ordinary", "reweighted", "nearest", "gated_shared",
           "specialist", "policy")


def paired(delta, business, draws=10_000):
    """Resample requests within business, keeping each request's three outcomes together."""
    rng = np.random.default_rng(53142)
    mean_delta = delta.mean(axis=0)
    samples = np.zeros(draws)
    for k in range(N):
        values = mean_delta[business == k]
        for offset in range(0, draws, 500):
            block = samples[offset:offset + 500]
            ids = rng.integers(len(values), size=(len(block), len(values)))
            block += values[ids].mean(axis=1) / N
    low, high = np.quantile(samples, (0.025, 0.975))
    return dict(difference=accuracy(delta, business), lower=float(low), upper=float(high))


def tradeoff(hits, business, focus):
    """Specialist minus shared, with non-target traffic shared equally across other bots."""
    delta = hits["specialist"][focus].astype(float) - hits["shared"][focus]
    by_bot = [float(delta[business == k].mean()) for k in range(N)]
    own = by_bot[focus]
    other = float(np.mean([a for k, a in enumerate(by_bot) if k != focus]))
    p = -other / (own - other) if own != other else None
    return dict(target=own, other=other, tie_share=p if p is not None and 0 <= p <= 1 else None)


def counts(hits, before):
    return dict(correct=int(hits.sum()), fixed=int((hits & ~before).sum()),
                broken=int((before & ~hits).sum()))


def report(predictions, y, owner, *, intervals=False):
    business = owner[y]
    hits = {k: predictions[k] == y for k in METHODS}
    target = business[None, :] == np.arange(N)[:, None]
    methods = {}
    for method, ok in hits.items():
        methods[method] = dict(
            equal_business=accuracy(ok, business),
            pooled=float(ok.mean()),
            equal_intent=float(np.mean([ok[:, y == i].mean() for i in np.unique(y)])),
            target=accuracy((ok & target).sum(0), business),
            other=accuracy((ok & ~target).sum(0) / (N - 1), business),
            **counts(ok, hits["base"]),
        )
    by_focus = {}
    for i, name in enumerate(BOTS):
        calls = predictions["calls"][i]
        entry = dict(
            target_requests=int(target[i].sum()),
            calls=int(calls.sum()),
            call_rate=float(calls.mean()),
            calls_on_other=int((calls & ~target[i]).sum()),
            specialist_minus_shared=tradeoff(hits, business, i),
        )
        for method, ok in hits.items():
            entry[method] = dict(
                equal_business=accuracy(ok[i], business),
                target_correct=int(ok[i, target[i]].sum()),
                **counts(ok[i], hits["base"][i]),
            )
        by_focus[name] = entry

    result = dict(
        requests=len(y), decisions=N * len(y), intents=len(np.unique(y)),
        methods=methods, by_focus=by_focus,
        specialist_vs_shared=counts(hits["specialist"], hits["shared"]),
    )
    if intervals:
        differences = {}
        for a, b in (("specialist", "shared"), ("specialist", "ordinary"),
                     ("specialist", "reweighted"), ("policy", "shared"), ("policy", "base"),
                     ("policy", "nearest"), ("specialist", "gated_shared")):
            differences[f"{a}_minus_{b}"] = paired(hits[a].astype(float) - hits[b], business)
        primary = differences["specialist_minus_shared"]
        result["comparisons"] = differences
        result["specialist_advantage"] = primary["difference"] >= 0.01 and primary["lower"] > 0
    return result
