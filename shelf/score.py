"""Standard-library replay of group results, request costs and paired intervals."""

from __future__ import annotations

from collections import Counter
from math import fsum
from random import Random

DRAWS, SEED = 10_000, 78734
COMPARISONS = (
    ("chosen", "simple"),  # Only primary contrast.
    ("chosen", "matched"),
    ("chosen", "tools"),
    ("chosen", "shared"),
    ("chosen", "leave"),
    ("online", "chosen"),
    ("online", "simple_online"),
    ("online", "reactive"),
    ("online", "shared"),
    ("online", "tools"),
    ("tools", "shared"),
    ("tools", "nearest"),
    ("tools", "lexical"),
    ("tools", "leave"),
    ("shared", "leave"),
    ("identity", "tools"),
    ("temporary", "chosen"),
    ("text_preview", "text_lexical"),
    ("text_preview", "text_routed"),
    ("text_preview", "identity"),
    ("text_preview", "chosen"),
    ("text_preview", "shared"),
    ("text_preview", "leave"),
    ("text_identity", "text_preview"),
    ("hybrid", "text_preview"),
)


def _applied(mask, bit):
    if mask < 0:
        return 0, 0
    return mask | bit, int(bool(bit & ~mask))


def actions(row, i):
    """Yield name, four sufficient statistics, actual specialist uses per request."""
    w = row["weights"][i]
    r = row["routed"][i]
    yield "leave", w[0], 0
    yield "shared", w[15], 0
    for name, route in (
        ("tools", "routed"),
        ("nearest", "nearest"),
        ("lexical", "lexical"),
        ("identity", "owner"),
    ):
        bit = row[route][i]
        yield name, w[bit], int(bool(bit))
    # Temporary blends may require several specialist additions.
    temp = row["temporary"][i]
    yield "temporary", w[temp], temp.bit_count()
    for name, seq in row["decisions"].items():
        mask, calls = _applied(seq[i], r)
        yield name, w[mask], calls
    chosen = row["decisions"]["chosen"][i]
    # Exact average over all identically sized permanent subsets. A disabled
    # policy always stays disabled. One draw per group has this same expectation.
    masks = [-1] if chosen == -1 else [m for m in range(16) if m.bit_count() == chosen.bit_count()]
    draws = [_applied(m, r) for m in masks]
    avg = [fsum(w[k][j] for k, _ in draws) / len(masks) for j in range(4)]
    yield "matched", avg, sum(n for _, n in draws) / len(masks)
    for name, selector in (
        ("text_preview", "preview"),
        ("text_routed", "routed"),
        ("text_lexical", "lexical"),
        ("text_identity", "owner"),
    ):
        bit = row[selector][i]
        yield name, row["text"][i][bit.bit_length()], 0
    yield "hybrid", row["hybrid"][i], int(bool(row["preview"][i]))


def _measure(group):
    result = {}
    for i, truth in enumerate(group["owner"]):
        for name, values, calls in actions(group, i):
            parts = result.setdefault(name, {})
            for subset in ("all", "returning" if truth else "new"):
                batch = parts.setdefault(subset, [0, 0, 0, 0, 0])
                for j, value in enumerate((*values, calls)):
                    batch[j] += value
    return result


def _mean(groups, method, key, requests):
    cols = list(zip(*(g[method][key] for g in groups), strict=True))
    loss, correct, repaired, spoiled, calls = map(sum, cols)
    n = requests * 96
    return dict(
        requests=requests,
        targets=n,
        nats=loss / n,
        correct=correct,
        accuracy=correct / n,
        repaired=repaired,
        spoiled=spoiled,
        calls=calls,
    )


def _ci(values, indexes):
    draws = sorted(sum(map(values.__getitem__, b)) / len(values) for b in indexes)
    return [draws[len(draws) // 40], draws[len(draws) - 1 - len(draws) // 40]]


def _compare(groups, a, b, indexes):
    n = 12 * 96
    saved = [(g[b]["all"][0] - g[a]["all"][0]) / n for g in groups]
    gained = [(g[a]["all"][1] - g[b]["all"][1]) * 100 / n for g in groups]
    return dict(
        nats=fsum(saved) / len(groups),
        ci_nats=_ci(saved, indexes),
        pp=fsum(gained) / len(groups),
        ci_pp=_ci(gained, indexes),
        wins=sum(x > 0 for x in saved),
        losses=sum(x < 0 for x in saved),
    )


def _switches(rows, key):
    seqs = [row["decisions"][key] for row in rows]
    return dict(
        changes=sum(a != b for seq in seqs for a, b in zip(seq, seq[1:])),
        masks={str(k): v for k, v in sorted(Counter(x for seq in seqs for x in seq).items())},
        shared_sum=sum(max(x, 0).bit_count() for seq in seqs for x in seq),
    )


def _routing(rows, k):
    pairs = [(r, o) for row in rows for r, o in zip(row[k], row["owner"], strict=True)]
    return dict(
        used=sum(r != 0 for r, _ in pairs),
        right=sum(bool(o) and r == o for r, o in pairs),
        wrong=sum(bool(o) and r != 0 and r != o for r, o in pairs),
        missed=sum(bool(o) and r == 0 for r, o in pairs),
        new_used=sum(o == 0 and r != 0 for r, o in pairs),
    )


def report(rows):
    groups = [_measure(row) for row in rows]
    ng = len(groups)
    counts = dict(all=12 * ng, returning=8 * ng, new=4 * ng)
    methods = {m: {k: _mean(groups, m, k, n) for k, n in counts.items()} for m in groups[0]}
    rng = Random(SEED)
    indexes = [[rng.randrange(ng) for _ in range(ng)] for _ in range(DRAWS)]
    return dict(
        groups=ng,
        targets=ng * 12 * 96,
        requests=ng * 12,
        methods=methods,
        decisions={k: _switches(rows, k) for k in rows[0]["decisions"]},
        routing={k: _routing(rows, k) for k in ("routed", "nearest", "lexical", "preview")},
        comparisons={f"{a}_over_{b}": _compare(groups, a, b, indexes) for a, b in COMPARISONS},
    )
