"""Paired group estimates. This reducer requires only the Python standard library."""

from math import fsum
from random import Random

METHODS = ("live", "once", "prior", "unshrunk", "carry", "retry", "gate")
TESTS = (
    ("carry", "once"),
    ("carry", "live"),
    ("carry", "prior"),
    ("carry", "unshrunk"),
    ("retry", "live"),
    ("gate", "live"),
    ("gate", "once"),
)
RATES = {"every": 1, "quarter": 4, "silent": 0}
SEED = 91012
DRAWS = 10000


def pool_keys(rows):
    """Publish groups of 3-4 readers and one group per banking locale."""
    if len(rows) == 14:
        return rows
    if len(rows) != 67:
        raise ValueError("Expected original keys")
    order = list(range(67))
    Random(SEED).shuffle(order)
    out = []
    for j in range(22):
        batch = [rows[i] for i in order[j::22]]
        totals = {
            k: [sum(row[k][h] for row in batch) for h in range(3)] for k in (*METHODS, "shared")
        }
        out.append(
            dict(n=sum(r["n"] for r in batch), sessions=sum(r["sessions"] for r in batch), **totals)
        )
    return out


def stats(rows, *, direct=False):
    """Contrast = nats saved, accuracy points gained and calls avoided per 100.

    With one trusted expert and no mixing, report fewer disagreements per
    100 instead of nats saved. The two tasks use different score scales.
    """
    n = sum(r["n"] for r in rows)

    def vector(r, m):
        if direct:
            h, b, c = r[m]
            return 100 * b, h, c
        g, w = r[m]
        return [(x + y / 66) / 2 for x, y in zip(g, w, strict=True)]

    tables = {}
    for key in (*METHODS, "shared") if direct else METHODS:
        metric, hits, calls = [
            fsum(col) for col in zip(*(vector(r, key) for r in rows), strict=True)
        ]
        tables[key] = dict(correct=hits, accuracy=hits / n, calls=calls, rate=calls / n)
        if direct:
            tables[key]["different"] = int(round(metric / 100))
        else:
            tables[key]["nats"] = metric / n
    rng = Random(SEED)
    draws = [[rng.randrange(len(rows)) for _ in rows] for _ in range(DRAWS)]
    size = [sum(rows[j]["n"] for j in ix) for ix in draws]

    def interval(x):
        ordered = sorted(
            fsum(map(x.__getitem__, ix)) / count for ix, count in zip(draws, size, strict=True)
        )
        return [fsum(x) / n, ordered[DRAWS // 40], ordered[-1 - DRAWS // 40]]

    effects = {}
    for a, b in TESTS:
        paired = []
        for r in rows:
            u, v = vector(r, a), vector(r, b)
            paired.append((v[0] - u[0], 100 * (u[1] - v[1]), 100 * (v[2] - u[2])))
        effects[a + "_over_" + b] = [interval(col) for col in zip(*paired, strict=True)]
    return dict(n=n, sessions=sum(r["sessions"] for r in rows), methods=tables, effects=effects)
