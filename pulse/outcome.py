"""Public, standard-library reduction of the rolling weight comparison."""

from math import fsum
from random import Random

DOMAINS = ("manuals", "articles")
CONTEXTS = ("full", "reset")
METHODS = "base write call stale initial next across prev cache call_cache uniform mix select retrieve".split()
PAIRS = [
    ("call", "write"),
    ("call", "base"),
    ("write", "base"),
    ("call", "initial"),
    ("call", "stale"),
    ("cache", "base"),
    ("call_cache", "cache"),
    ("call_cache", "call"),
    ("retrieve", "write"),
    ("retrieve", "base"),
    ("call", "retrieve"),
    ("mix", "base"),
    ("mix", "uniform"),
    ("mix", "call"),
    ("select", "call"),
    ("select", "base"),
    ("cache", "call"),
]
DRAWS = 10000
SEED = 90414
N = 4 * 288


def group(record):
    def metrics(row):
        loss, hits, repairs, spoils = row
        return dict(
            nats=loss / N, correct=hits, accuracy=hits / N, repaired=repairs, spoiled=spoils
        )

    return {m: metrics(record["metrics"][m]) for m in METHODS}


def draw(n):
    rng = Random(SEED)
    return [[i * n + rng.randrange(n) for i in range(2) for _ in range(n)] for _ in range(DRAWS)]


def bounds(values, draws):
    x = sorted(sum(map(values.__getitem__, ix)) / len(ix) for ix in draws)
    return [x[len(x) // 40], x[-1 - len(x) // 40]]


def average(values):
    return fsum(values) / len(values)


def compare(loss, hits, draws):
    pp = [100 * x / N for x in hits]
    return dict(
        nats=average(loss),
        net=sum(hits),
        pp=average(pp),
        wins=sum(d > 0 for d in loss),
        losses=sum(d < 0 for d in loss),
        ci_nats=bounds(loss, draws),
        ci_pp=bounds(pp, draws),
    )


def differences(rows, a, b):
    return (
        [q[b]["nats"] - q[a]["nats"] for q in rows],
        [q[a]["correct"] - q[b]["correct"] for q in rows],
    )


def boundary(rows, metric):
    def avg(m):
        return average([r[m][metric] for r in rows])

    miss = average([avg(k) for k in ("next", "across", "prev")])
    hit = avg("call")
    shared = avg("write")
    # This assumes independent, uniform assignment errors in reads only.
    return dict(
        wrong=miss,
        right=hit,
        shared=shared,
        equal_at=(shared - miss) / (hit - miss) if hit != miss else None,
    )


def reduce_rows(raw, draws=None):
    rows = list(map(group, raw))
    n = len(rows) * N
    totals = {}
    for m in METHODS:
        totals[m] = dict(
            nats=average([r[m]["nats"] for r in rows]),
            accuracy=average([r[m]["accuracy"] for r in rows]),
            **{k: sum(r[m][k] for r in rows) for k in ("correct", "repaired", "spoiled")},
        )
    counters = {
        field: [fsum(z[i] for r in raw for z in r[field]) / n for i in range(3)]
        for field in ("actions", "posterior")
    }
    routes = sum(i == choice for r in raw for i, row in enumerate(r["route"]) for choice in row)
    crossings = {k: boundary(rows, k) for k in ("nats", "accuracy")}
    out = dict(
        targets=n,
        results=totals,
        route_matches=routes,
        routes=n // 96,
        break_even=crossings,
        **counters,
    )
    if draws:
        out["contrasts"] = {
            f"{a}_over_{b}": compare(*differences(rows, a, b), draws) for a, b in PAIRS
        }
    return out


def report(panels):
    sizes = [len(panels[d]) for d in DOMAINS]
    if sizes[0] != sizes[1] or not sizes[0]:
        raise ValueError("Need both balanced sources")
    draws = draw(sizes[0])
    results = {}
    delta = []
    for ctx in CONTEXTS:
        groups = {d: [q[ctx] for q in panels[d]] for d in DOMAINS}
        joined = groups["manuals"] + groups["articles"]
        results[ctx] = {k: reduce_rows(rows) for k, rows in groups.items()}
        results[ctx]["all"] = reduce_rows(joined, draws)
        delta.append(differences(list(map(group, joined)), "call", "write"))
    contrast = [[b - a for a, b in zip(x, y, strict=True)] for x, y in zip(*delta, strict=True)]
    results["specialist_advantage_reset_minus_full"] = compare(*contrast, draws)
    return results
