"""Exact expectations over possible routing errors and paired cluster resamples."""

from math import fsum
from random import Random

SEED = 90514
DRAWS = 10000
BANDS = ("first4", "next12", "last16")
SCENARIOS = ("every", "quarter")
SLICES = ("right", "wrong")
METHODS = (
    "shared",
    "call",
    "static",
    "fresh",
    "uniform",
    "two",
    "pick",
    "guard_two",
    "three",
    "guard",
)
PAIRS = (
    ("guard", "static"),
    ("guard", "shared"),
    ("guard", "call"),
    ("guard", "fresh"),
    ("guard", "two"),
    ("guard", "three"),
    ("guard", "guard_two"),
    ("guard", "uniform"),
    ("guard", "pick"),
    ("three", "two"),
    ("three", "static"),
    ("guard_two", "two"),
)
MULT = 66


def total(rows, arm, method, bands=BANDS):
    selected = [r["stages"][b] for r in rows for b in bands]
    n = sum(d["n"] for d in selected) * (1 if arm == "right" else MULT)
    loss, hits, gain, harm, calls = zip(*(d[arm][method] for d in selected), strict=True)
    return (n, fsum(loss), sum(hits), sum(gain), sum(harm), sum(calls))


def rates(entry):
    n, nll, hits, gain, harm, calls = entry
    return dict(
        loss=nll / n,
        accuracy=hits / n,
        call_rate=calls / n,
        hits=hits,
        fixed=gain,
        broken=harm,
        calls=calls,
    )


def combine(rt, wt, correct=0.5):
    if rt[0] * MULT != wt[0] or not 0 <= correct <= 1:
        raise ValueError("Inconsistent pair")
    return (
        rt[0],
        *(correct * x + (1 - correct) * y / MULT for x, y in zip(rt[1:], wt[1:], strict=True)),
    )


def summary(rows, bands=BANDS):
    comp = {arm: {m: total(rows, arm, m, bands) for m in METHODS} for arm in SLICES}
    right, wrong = comp["right"], comp["wrong"]
    mixed = {m: combine(right[m], wrong[m]) for m in METHODS}
    return dict(
        n=mixed["shared"][0],
        right={m: rates(right[m]) for m in METHODS},
        wrong={m: rates(wrong[m]) for m in METHODS},
        half={m: rates(v) for m, v in mixed.items()},
    )


def draws(rows):
    r = Random(SEED)
    return [[r.randrange(len(rows)) for _ in rows] for _ in range(DRAWS)]


def bounds(sums, sizes, resamples):
    values = sorted(
        fsum(map(sums.__getitem__, ids)) / n for ids, n in zip(resamples, sizes, strict=True)
    )
    return [values[DRAWS // 40], values[-1 - DRAWS // 40]]


def report(raw):
    out = {}
    for mode in SCENARIOS:
        rows = raw[mode]
        groups = [summary([r]) for r in rows]
        bag = draws(rows)
        sizes = [sum(groups[j]["n"] for j in ids) for ids in bag]
        data = summary(rows)
        tests = {}
        for left, right in PAIRS:
            info = {}
            for k, scale, sign in (("loss", 1, -1), ("accuracy", 100, 1), ("call_rate", 100, -1)):
                sums = [
                    scale * sign * (g["half"][left][k] - g["half"][right][k]) * g["n"]
                    for g in groups
                ]
                info[k] = [fsum(sums) / data["n"], *bounds(sums, sizes, bag)]
            tests[f"{left}_over_{right}"] = info
        out[mode] = dict(
            sessions=sum(r["sessions"] for r in rows),
            all=data,
            parts={b: summary(rows, [b]) for b in BANDS},
            tests=tests,
        )
    return out
