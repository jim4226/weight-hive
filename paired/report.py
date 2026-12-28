"""Audit paired dialogue counts and compare strict pair accuracy across domains."""

from __future__ import annotations

import random

ARMS = ("base", "checked", "count", "share")
PAIRS = 16
METRICS = (
    "strict_both",
    "trimmed_both",
    "strict_single",
    "trimmed_single",
    "stopped",
    "same_reply",
    "first_correct",
    "strict_gains",
    "strict_losses",
)
LIMITS = (16, 16, 32, 32, 32, 16, 32, 16, 16)
CONTRASTS = (
    ("checked", "base"),
    ("count", "base"),
    ("share", "base"),
    ("checked", "count"),
    ("checked", "share"),
)


def _names(values, size):
    if (
        not isinstance(values, list)
        or len(values) != size
        or not all(isinstance(v, str) and v.strip() for v in values)
        or values != sorted(set(values))
    ):
        raise ValueError("Expected distinct sorted domain names")


def _validate(row):
    if (
        not isinstance(row, list)
        or len(row) != len(METRICS)
        or any(
            type(n) is not int or not 0 <= n <= limit
            for n, limit in zip(row, LIMITS, strict=True)
        )
    ):
        raise ValueError("Invalid paired counts")
    both, trimmed, single, relaxed, stopped, same = row[:6]
    # A pair outside the both-correct set contributes at most one hit.
    for n, hits in ((both, single), (trimmed, relaxed)):
        if not 2 * n <= hits <= PAIRS + n:
            raise ValueError("Inconsistent pair and single counts")
    # Each pair newly solved by stripping needs at least one newly correct reply.
    if not 0 <= trimmed - both <= relaxed - single:
        raise ValueError("Invalid whitespace comparison")
    # Gold strings differ even after stripping. Equal replies require two
    # stops and at least one incorrect reply, disjoint from trimmed successes.
    if stopped < max(2 * (trimmed + same), relaxed + same):
        raise ValueError("Inconsistent equal replies or stop counts")


def _accumulate(records, old, domains):
    missing = {
        (d, fold, seed)
        for d in domains
        for fold in range(4)
        if d not in old or old.index(d) % 4 == fold
        for seed in range(4)
    }
    if not isinstance(records, list) or len(records) != len(missing):
        raise ValueError("Expected the complete paired schedule")
    frozen = {}
    sums = {d: {arm: dict.fromkeys(METRICS, 0) for arm in ARMS} for d in domains}
    for record in records:
        if not isinstance(record, dict) or set(record) != {
            "domain",
            "fold",
            "seed",
            "arms",
        }:
            raise ValueError("Invalid paired record")
        d, fold, seed = record["domain"], record["fold"], record["seed"]
        if (
            not isinstance(d, str)
            or type(fold) is not int
            or type(seed) is not int
            or (d, fold, seed) not in missing
        ):
            raise ValueError("Unexpected or repeated history")
        missing.remove((d, fold, seed))
        arms = record["arms"]
        if not isinstance(arms, dict) or set(arms) != set(ARMS):
            raise ValueError("Invalid comparison arms")
        for arm in ARMS:
            row = arms[arm]
            _validate(row)
            gains, losses = row[-2:]
            if arm == "base" and (gains or losses or frozen.setdefault(d, row) != row):
                raise ValueError("Inconsistent frozen reference")
            base = arms["base"][0]
            if gains > PAIRS - base or losses > base or row[0] != base + gains - losses:
                raise ValueError("Impossible strict pair flips")
            for metric, n in zip(METRICS, row, strict=True):
                sums[d][arm][metric] += n
    return sums


def _interval(delta, draws, total):
    sums = sorted(sum(map(delta.__getitem__, draw)) for draw in draws)

    def percentile(n):
        # Interpolate at (N - 1) times n/40, rounding only after conversion.
        i, r = divmod((len(sums) - 1) * n, 40)
        return round(100 * ((40 - r) * sums[i] + r * sums[i + 1]) / (40 * total), 5)

    return [percentile(1), percentile(39)]


def _group(sums, histories, *, bootstrap):
    size = len(sums)
    denominators = {
        metric: histories * limit for metric, limit in zip(METRICS, LIMITS, strict=True)
    }
    # Every domain within the group has the same number of histories.
    percent = {
        arm: {
            metric: round(
                100 * sum(s[arm][metric] for s in sums.values()) / (size * n), 5
            )
            for metric, n in denominators.items()
        }
        for arm in ARMS
    }
    if bootstrap:
        rng = random.Random(92573)
        draws = [rng.choices(range(size), k=size) for _ in range(10_000)]
    contrasts = {}
    total = size * denominators["strict_both"]
    for arm, ref in CONTRASTS:
        delta = [s[arm]["strict_both"] - s[ref]["strict_both"] for s in sums.values()]
        est = {"delta": round(100 * sum(delta) / total, 5)}
        if bootstrap:
            est["interval"] = _interval(delta, draws, total)
        contrasts[f"{arm}_vs_{ref}"] = est
    return {
        "n_domains": size,
        "histories_per_domain": histories,
        "denominators_per_domain": denominators,
        "sums": sums,
        "percent": percent,
        "strict_both": contrasts,
    }


def summarize(records, old, domains):
    """Validate all histories. Keep the original fold index when a domain drops out."""
    _names(old, 16)
    _names(domains, 18)
    if len(set(old).intersection(domains)) != 15:
        raise ValueError("Expected 15 held and 3 outside domains")
    sums = _accumulate(records, old, domains)
    held = {d: sums[d] for d in domains if d in old}
    outside = {d: sums[d] for d in domains if d not in old}
    return {
        "held": _group(held, 4, bootstrap=True),
        "outside": _group(outside, 16, bootstrap=False),
    }
