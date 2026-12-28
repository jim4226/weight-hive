"""Exploratory comparison at fixed permanent-write and specialist-call counts.

One whole shelf receives a uniformly sampled placement, including the chosen
placement itself. Enumerate that expectation exactly, conditional on the
evaluation prefix routes. This matches the number of update applications,
without claiming equal update norms, affected requests or running time.
"""

from collections import Counter
from math import fsum, isfinite
from random import Random

SEED, DRAWS = 78735, 10_000
REQUESTS, WIDTH = 12, 96
TARGETS = REQUESTS * WIDTH


def _fixed(path, allowed):
    if (
        len(path) != REQUESTS
        or any(type(m) is not int or m not in allowed for m in path)
        or len(set(path)) != 1
    ):
        raise ValueError("Expected one frozen strategy for the entire shelf")
    return path[0]


def _group(row):
    chosen = _fixed(row["decisions"]["chosen"], range(-1, 16))
    simple = _fixed(row["decisions"]["simple"], (-1, 0, 15))
    routes, table = row["routed"], row["weights"]
    if (
        len(routes) != REQUESTS
        or any(type(b) is not int or b not in (0, 1, 2, 4, 8) for b in routes)
        or len(table) != REQUESTS
        or any(len(request) != 16 for request in table)
    ):
        raise ValueError("Expected 12 routed requests and 16 subsets per request")

    def calls(mask):
        return sum(bool(bit & ~mask) for bit in routes) if mask >= 0 else 0

    writes = max(0, chosen).bit_count()
    count = calls(chosen)
    valid = (
        [-1]
        if chosen == -1
        else [m for m in range(16) if m.bit_count() == writes and calls(m) == count]
    )

    def outcomes(mask):
        for request, bit in zip(table, routes):
            loss, hits, _, _ = request[0 if mask == -1 else mask | bit]
            if not isfinite(loss) or loss < 0 or type(hits) is not int or not 0 <= hits <= WIDTH:
                raise ValueError("Invalid counterfactual outcomes")
            yield loss, hits

    actual = list(outcomes(chosen))
    differences, hit_delta = [], 0
    for mask in valid:
        for (a, ha), (b, hb) in zip(actual, outcomes(mask)):
            differences.append(b - a)
            hit_delta += ha - hb
    # Difference first so a placement matched only to itself is an exact tie.
    return dict(
        mask=chosen,
        different=chosen != simple,
        writes=writes,
        calls=count,
        matches=len(valid),
        loss=fsum(x for x, _ in actual),
        hits=sum(h for _, h in actual),
        saved=fsum(differences) / len(valid),
        gained=hit_delta / len(valid),
    )


def _intervals(groups):
    """Restart the same seeded generator per subset. Pair both metrics on every draw."""
    n = len(groups)
    if not n:
        return None, None
    rng = Random(SEED)
    losses, points = [], []
    for _ in range(DRAWS):
        sample = [groups[rng.randrange(n)] for _ in range(n)]
        losses.append(fsum(g["saved"] for g in sample) / (n * TARGETS))
        points.append(100 * fsum(g["gained"] for g in sample) / (n * TARGETS))

    def bounds(draws):
        draws.sort()
        return [draws[DRAWS // 40], draws[-1 - DRAWS // 40]]

    return bounds(losses), bounds(points)


def _summary(groups):
    n = len(groups)
    targets = n * TARGETS
    writes = sum(g["writes"] for g in groups)
    calls = sum(g["calls"] for g in groups)
    loss = fsum(g["loss"] for g in groups)
    hits = sum(g["hits"] for g in groups)
    saved = fsum(g["saved"] for g in groups)
    gained = fsum(g["gained"] for g in groups)
    ci_nats, ci_pp = _intervals(groups)

    def histogram(field):
        counts = Counter(g[field] for g in groups)
        return {str(k): v for k, v in sorted(counts.items())}

    def scores(nats, correct):
        return dict(
            nats=nats / targets if n else None,
            correct=correct,
            accuracy=correct / targets if n else None,
        )

    return dict(
        groups=n,
        requests=n * REQUESTS,
        targets=targets,
        writes=writes,
        shared_applications=writes * REQUESTS,
        calls=calls,
        applications=writes * REQUESTS + calls,
        different_from_simple=sum(g["different"] for g in groups),
        mixed=sum(0 < g["mask"] < 15 for g in groups),
        mask_counts=histogram("mask"),
        call_counts=histogram("calls"),
        match_counts=histogram("matches"),
        chosen=scores(loss, hits),
        matched=scores(loss + saved, hits - gained),
        nats=saved / targets if n else None,
        ci_nats=ci_nats,
        pp=100 * gained / targets if n else None,
        ci_pp=ci_pp,
        wins=sum(g["saved"] > 0 for g in groups),
        losses=sum(g["saved"] < 0 for g in groups),
        ties=sum(g["saved"] == 0 for g in groups),
    )


def report(rows):
    """Summarize all groups and the subset with at least two eligible placements.

    Positive nats saved per token and percentage points gained favor chosen.
    Wins, losses and ties refer to group loss. Mixed means one to three writes.
    Match counts include the selected mask. Empty subsets have null rates and CIs.
    """
    groups = [_group(row) for row in rows]
    if not groups:
        raise ValueError("Need at least one shelf")
    return dict(
        seed=SEED,
        draws=DRAWS,
        all=_summary(groups),
        alternatives=_summary([g for g in groups if g["matches"] > 1]),
    )
