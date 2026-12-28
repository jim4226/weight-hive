"""Paired reader-group resampling for the learned update rule."""

from math import fsum
from random import Random

TYPES = ("fixed", "scalar", "diagonal", "dense", "diagonal_part")
METHODS = [f"{a}{b}" for a in ("fresh_", "guard_") for b in TYPES]
SEED = 90612
DRAWS = 10000
PAIRS = [
    (prefix + "dense", prefix + other)
    for prefix in ("fresh_", "guard_")
    for other in ("fixed", "scalar", "diagonal", "diagonal_part")
]
PAIRS.extend([("fresh_diagonal", "fresh_fixed"), ("guard_diagonal", "guard_fixed")])


def mixed(row, name):
    good, bad = row[name]
    return [(x + y / 66) / 2 for x, y in zip(good, bad, strict=True)]


def summary(rows):
    sizes = [r["n"] for r in rows]
    n = sum(sizes)
    out = {"requests": n, "metrics": {}, "effects": {}}
    random = Random(SEED)
    draws = [[random.randrange(len(rows)) for _ in rows] for _ in range(DRAWS)]
    denom = [sum(map(sizes.__getitem__, d)) for d in draws]

    def effect(values):
        ratios = sorted(
            fsum(map(values.__getitem__, sample)) / m
            for sample, m in zip(draws, denom, strict=True)
        )
        return [fsum(values) / n, ratios[DRAWS // 40], ratios[-1 - DRAWS // 40]]

    for name in METHODS:
        columns = {}
        for arm in ("right", "wrong", "half"):
            entries = [
                r[name][0]
                if arm == "right"
                else ([v / 66 for v in r[name][1]] if arm == "wrong" else mixed(r, name))
                for r in rows
            ]
            values = [fsum(c) / n for c in zip(*entries, strict=True)]
            columns[arm] = dict(zip(("loss", "accuracy", "call_rate"), values, strict=True))
        out["metrics"][name] = columns
    for a, b in PAIRS:
        d = [
            [y[0] - x[0], 100 * (x[1] - y[1]), 100 * (y[2] - x[2])]
            for x, y in ((mixed(r, a), mixed(r, b)) for r in rows)
        ]
        out["effects"][f"{a}_over_{b}"] = [effect(list(c)) for c in zip(*d, strict=True)]
    return out
