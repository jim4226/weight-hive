"""Stratified paired intervals and a separate look at unfamiliar documents."""

from __future__ import annotations

from math import fsum
from random import Random

DOMAINS = ("manuals", "articles")
METHODS = (
    "leave write call forced accept preview preview_write preview_call "
    "check check_write check_call identity frozen pick restart revisit nearby "
    "revisit_write revisit_call all all_write all_call all_routes commit"
).split()
PAIRS = [
    ("revisit", "preview"),
    ("revisit", "frozen"),
    ("revisit", "pick"),
    ("revisit", "restart"),
    ("revisit", "nearby"),
    ("revisit", "leave"),
    ("revisit", "forced"),
    ("check", "forced"),
    ("check", "preview"),
    ("preview", "accept"),
    ("preview", "leave"),
    ("preview", "forced"),
    ("preview", "identity"),
    ("call", "write"),
    ("call", "leave"),
    ("write", "leave"),
    ("check_write", "check"),
    ("check_call", "check"),
    ("preview_call", "preview"),
    ("preview_write", "preview"),
    ("nearby", "forced"),
    ("nearby", "check"),
    ("nearby", "preview"),
    ("revisit_write", "revisit"),
    ("revisit_call", "revisit"),
    ("all", "revisit"),
    ("all", "identity"),
    ("all", "preview"),
    ("all", "leave"),
    ("all_write", "all"),
    ("all_call", "all"),
    ("all_routes", "all"),
    ("commit", "revisit"),
    ("commit", "preview"),
    ("commit", "leave"),
]
SEED = 90314
DRAWS = 10000


def _bootstrap(sizes):
    rng = Random(SEED)
    if not sizes or min(sizes) < 1 or min(sizes) != max(sizes):
        raise ValueError("Complete balanced domains required")
    return [
        [i * n + rng.randrange(n) for i, n in enumerate(sizes) for _ in range(n)]
        for _ in range(DRAWS)
    ]


def _bounds(values, draws):
    mean = sorted(sum(map(values.__getitem__, d)) / len(values) for d in draws)
    return [mean[DRAWS // 40], mean[-1 - DRAWS // 40]]


def _metrics(rows, key):
    loss, correct, fixed, spoiled = map(fsum, zip(*(r["metrics"][key] for r in rows), strict=True))
    count = len(rows) * 96
    return dict(
        nats=loss / count,
        accuracy=correct / count,
        correct=int(correct),
        repaired=int(fixed),
        spoiled=int(spoiled),
    )


def _contrast(cells, a, b, draws):
    loss = [r[b]["nats"] - r[a]["nats"] for r in cells]
    pp = [100 * (r[a]["accuracy"] - r[b]["accuracy"]) for r in cells]
    return dict(
        nats=fsum(loss) / len(loss),
        pp=fsum(pp) / len(pp),
        ci_nats=_bounds(loss, draws),
        ci_pp=_bounds(pp, draws),
        wins=sum(x > 0 for x in loss),
        losses=sum(x < 0 for x in loss),
        net=sum(r[a]["correct"] - r[b]["correct"] for r in cells),
    )


def _notes(rows, cut):
    def count(flag):
        return sum(bool(flag(r)) for r in rows)

    counters = {}
    for key in ("nearest", "best"):
        counters[key] = {
            "right": count(lambda r: r[key] == r["owner"]),
            "used": count(lambda r: r["gains"][r[key] - 1] >= cut),
            "used_right": count(lambda r: r["gains"][r[key] - 1] >= cut and r[key] == r["owner"]),
        }
    return dict(
        **counters,
        start=fsum(r["start"] for r in rows) / len(rows),
        mass=[fsum(r["mass"][i] for r in rows) / len(rows) for i in range(4)],
        picked=sum(r["picked"] for r in rows),
        switches=sum(r["switches"] for r in rows),
        extra=sum(r["extra"] for r in rows),
        immediate=count(lambda r: r["extra"] == 0),
        accepted=count(lambda r: r["final"] > 0),
        declined=count(lambda r: r["final"] == 0),
        undecided=count(lambda r: r["final"] < 0),
    )


def _summary(groups, draws, cut, pairs):
    rows = [r for g in groups for r in g]
    cells = [{k: _metrics(g, k) for k in METHODS} for g in groups]
    return dict(
        requests=len(rows),
        targets=96 * len(rows),
        methods={k: _metrics(rows, k) for k in METHODS},
        contrasts={f"{a}_over_{b}": _contrast(cells, a, b, draws) for a, b in pairs},
        routes=_notes(rows, cut),
    )


def report(domains, cut):
    combined = [g for d in DOMAINS for g in domains[d]]
    draws = _bootstrap([len(domains[k]) for k in DOMAINS])
    other = _bootstrap([len(domains[DOMAINS[0]])])
    split_pairs = [
        ("revisit", "preview"),
        ("revisit", "leave"),
        ("preview", "leave"),
        ("forced", "leave"),
        ("all", "leave"),
        ("all", "preview"),
        ("all", "revisit"),
        ("commit", "revisit"),
        ("nearby", "forced"),
        ("check", "forced"),
        ("preview_call", "preview"),
        ("preview_write", "preview"),
    ]
    result = {"all": _summary(combined, draws, cut, PAIRS)}
    for name, flag in (("returning", True), ("new", False)):
        subset = [[r for r in group if bool(r["owner"]) == flag] for group in combined]
        result[name] = _summary(subset, draws, cut, split_pairs)
    for key in DOMAINS:
        result[key] = _summary(domains[key], other, cut, split_pairs)
    return result
