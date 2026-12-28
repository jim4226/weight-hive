"""Offline scoring from anonymous paired group totals. Requires only the standard library."""

from math import fsum
from random import Random

DRAWS = 10000
SEED = 90911
METHODS = ("live", "local", "once", "repeat", "drop", "four", "disagree", "simple")
PAIRS = (
    ("once", "live"),
    ("once", "local"),
    ("once", "repeat"),
    ("once", "drop"),
    ("four", "live"),
    ("disagree", "four"),
    ("simple", "once"),
)
SCHEDULES = {"every": 1, "quarter": 4, "silent": 0}
MARGINS = {"loss_nats": 0.01, "accuracy_pp": 0.25}


def combine(row, method, p):
    good, bad = row[method]
    return [p * a + (1 - p) * b / 66 for a, b in zip(good, bad, strict=True)]


def report(rows):
    n = sum(row["n"] for row in rows)
    tables = {}
    for name, p in (("half", 0.5), ("right", 1), ("wrong", 0)):
        tables[name] = {}
        for key in METHODS:
            loss, correct, calls = [
                fsum(col) for col in zip(*(combine(r, key, p) for r in rows), strict=True)
            ]
            tables[name][key] = dict(
                nats=loss / n, accuracy=correct / n, calls=calls, rate=calls / n
            )

    rng = Random(SEED)
    draws = [[rng.randrange(len(rows)) for _ in rows] for _ in range(DRAWS)]
    sizes = [sum(rows[i]["n"] for i in d) for d in draws]

    def interval(values):
        quantiles = sorted(
            fsum(map(values.__getitem__, draw)) / count
            for draw, count in zip(draws, sizes, strict=True)
        )
        return [fsum(values) / n, quantiles[DRAWS // 40], quantiles[-1 - DRAWS // 40]]

    gaps = {}
    for a, b in PAIRS:
        diffs = []
        for r in rows:
            x, y = combine(r, a, 0.5), combine(r, b, 0.5)
            diffs.append((y[0] - x[0], 100 * (x[1] - y[1]), 100 * (y[2] - x[2])))
        gaps[f"{a}_over_{b}"] = [interval(col) for col in zip(*diffs, strict=True)]
    return dict(n=n, sessions=sum(r["sessions"] for r in rows), tables=tables, effects=gaps)
