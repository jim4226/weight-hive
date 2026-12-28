"""Standard-library summary of the auxiliary next-token prediction audit."""

import math
from statistics import fmean

from .analysis import rounded, demand

TAGS = ("checked", "share", "blind", "distill")
DOMAINS = ("manuals", "articles")
METRICS = ("nats", "accuracy", "changed")
TOKENS = 512


def limits(rows):
    return dict(mean=fmean(rows), low=min(rows), high=max(rows))


def validate(r):
    s, h, c = r
    demand(isinstance(s, (float, int)) and math.isfinite(s) and s >= 0, "Invalid loss")
    demand(
        type(h) is int and type(c) is int and 0 <= h <= TOKENS and 0 <= c <= TOKENS, "Invalid hits"
    )
    return s, h, c


def aggregate(records):
    out = {}
    for domain in DOMAINS:
        data = records[domain]
        s, h, c = validate(data["start"])
        demand(c == 0, "Base disagrees with itself")
        out[domain] = dict(start=dict(nats=s / TOKENS, accuracy=100 * h / TOKENS))
        for tag in TAGS:
            rows = data[tag]
            demand(len(rows) == 80, "Wrong number of trajectories")
            result = []
            for r in rows:
                n, a, d = validate(r)
                demand(abs(a - h) <= d, "Hit change exceeds number of different answers")
                result.append(((n - s) / TOKENS, 100 * (a - h) / TOKENS, 100 * d / TOKENS))
            out[domain][tag] = {
                key: limits(col) for key, col in zip(METRICS, zip(*result), strict=True)
            }
    return rounded(out)
