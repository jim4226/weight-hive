"""Bootstrap intact groups separately in each domain, with equal domain weights."""

from __future__ import annotations

from random import Random
from math import fsum

DRAWS = 10_000
SEED = 90214
DOMAINS = ("manuals", "articles")
METHODS = "leave sum average gated nearest write call bigger_write bigger_call large choose blend fixed shrink half read".split()
PAIRS = (
    ("call", "write"),  # The only primary comparison
    ("bigger_call", "bigger_write"),
    ("call", "leave"),
    ("write", "leave"),
    ("call", "nearest"),
    ("nearest", "gated"),
    ("write", "sum"),
    ("average", "write"),
    ("bigger_call", "call"),
    ("bigger_write", "write"),
    ("large", "gated"),
    ("large", "nearest"),
    ("choose", "call"),
    ("blend", "fixed"),
    ("blend", "call"),
    ("shrink", "large"),
    ("shrink", "half"),
    ("shrink", "gated"),
    ("read", "large"),
    ("read", "gated"),
    ("read", "leave"),
)
N = 12 * 96


def _reduce(rows, method):
    metric = [r["metrics"][method] for r in rows]
    total, good, repaired, spoiled = map(sum, zip(*metric, strict=True))
    return dict(
        nats=total / (len(rows) * 96),
        correct=good,
        accuracy=good / (len(rows) * 96),
        repaired=repaired,
        spoiled=spoiled,
    )


def _sample(sizes):
    if not sizes or min(sizes) < 1 or len(set(sizes)) != 1:
        raise ValueError("Expected complete and balanced domains")
    rng = Random(SEED)
    strata = [(k * n, n) for k, n in enumerate(sizes)]
    return [
        [start + rng.randrange(n) for start, n in strata for _ in range(n)] for _ in range(DRAWS)
    ]


def _interval(gain, draws):
    stats = sorted(sum(map(gain.__getitem__, draw)) / len(gain) for draw in draws)
    return [stats[DRAWS // 40], stats[-1 - DRAWS // 40]]


def _compare(metrics, a, b, draws):
    saved = [m[b]["nats"] - m[a]["nats"] for m in metrics]
    differences = [m[a]["correct"] - m[b]["correct"] for m in metrics]
    gains = [100 * x / N for x in differences]
    return dict(
        nats=fsum(saved) / len(saved),
        ci_nats=_interval(saved, draws),
        pp=fsum(gains) / len(gains),
        ci_pp=_interval(gains, draws),
        net=sum(differences),
        wins=sum(x > 0 for x in saved),
        losses=sum(x < 0 for x in saved),
    )


def summarize(banks):
    draws = _sample([len(bank) for bank in banks])
    groups = [g for bank in banks for g in bank]
    group_metrics = [{m: _reduce(g["rows"], m) for m in METHODS} for g in groups]
    rows = [r for g in groups for r in g["rows"]]
    splits = dict(
        all=rows, returning=[r for r in rows if r["owner"]], new=[r for r in rows if not r["owner"]]
    )
    return dict(
        groups=len(groups),
        requests=len(rows),
        targets=len(rows) * 96,
        correct_source=sum(r["owner"] == r["nearest"] for r in rows),
        gated_uses=sum(r["gated"] != 0 for r in rows),
        actions=list(map(sum, zip(*(r["actions"] for r in rows), strict=True))),
        switches=sum(r["transitions"] for r in rows),
        mean_large_fraction=fsum(r["large_fraction"] for r in rows) / len(rows),
        largest_norm_discrepancy=max(g["relative_error"] for g in groups),
        methods={m: {k: _reduce(s, m) for k, s in splits.items()} for m in METHODS},
        contrasts={f"{a}_over_{b}": _compare(group_metrics, a, b, draws) for a, b in PAIRS},
    )


def report(bank):
    return dict(
        all=summarize([bank[k] for k in DOMAINS]),
        **{name: summarize([bank[name]]) for name in DOMAINS},
    )
