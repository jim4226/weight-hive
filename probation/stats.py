"""Aggregate public task counts. Only the Python standard library is needed."""

from __future__ import annotations

import random
from functools import lru_cache
from statistics import fmean

POLICIES = (
    "checked",
    "rescue",
    "wait",
    "probation",
    "private",
    "count",
    "student",
    "future",
    "base",
    "fork",
    "local48",
)
PAIRS = (
    ("probation", "wait"),
    ("probation", "checked"),
    ("wait", "rescue"),
    ("rescue", "checked"),
    ("probation", "private"),
    ("future", "student"),
    ("student", "probation"),
    ("future", "probation"),
    ("probation", "count"),
    ("probation", "fork"),
    ("probation", "local48"),
    ("probation", "base"),
    ("future", "base"),
    ("checked", "base"),
    ("private", "base"),
    ("fork", "base"),
    ("local48", "base"),
    ("count", "base"),
    ("rescue", "base"),
    ("wait", "base"),
    ("student", "base"),
)


@lru_cache(maxsize=1)
def draws(n):
    rng = random.Random(202612281)
    return [rng.choices(range(n), k=n) for _ in range(10000)]


def interval(d):
    # Equal task weighting for all paired contrasts. Same draws throughout.
    vals = sorted(sum(map(d.__getitem__, sample)) / len(d) for sample in draws(len(d)))
    return [vals[249], vals[9749]]


def contrast(a, b):
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        delta=fmean(delta),
        interval=interval(delta),
        better=sum(x > 0 for x in delta),
        tied=sum(x == 0 for x in delta),
        worse=sum(x < 0 for x in delta),
    )


def clean(a):
    if isinstance(a, dict):
        return {k: clean(v) for k, v in a.items()}
    if isinstance(a, list):
        return [clean(v) for v in a]
    return round(a, 7) if isinstance(a, float) else a


def signed_rows(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def scores(raw):
    sizes = raw["sizes"]
    selected = [i for i, w in enumerate(sizes) if w]
    if (
        len(sizes) != 55
        or not selected
        or any(w and (w < 16 or w > 32 or w % 2) for w in sizes)
    ):
        raise ValueError("Unexpected fresh task count")
    data = raw["counts"]
    if sorted(data) != sorted(POLICIES):
        raise ValueError("Missing intervention")
    results = {}
    table = {}
    for name in POLICIES:
        p = data[name]
        readings = []
        for mode, visits in (
            ("panel", 16),
            ("first", 64),
            ("end", 64),
            ("cap", 64),
            ("parent", 64),
        ):
            lst = p[mode] if mode == "panel" else [p[mode]]
            if len(lst) != (5 if mode == "panel" else 1):
                raise ValueError("Missing checkpoints")
            for row in lst:
                if len(row) != 55 or any(
                    type(x) is not int or x < 0 or x > visits * w
                    for x, w in zip(row, sizes)
                ):
                    raise ValueError("Invalid count")
                readings.append(
                    [100.0 * row[i] / (visits * sizes[i]) for i in selected]
                )
        table[name] = dict(
            new=readings[4],
            first=readings[5],
            end=readings[6],
            cap=readings[7],
            parent=readings[8],
        )
        vals = [fmean(z) for z in readings[:5]]
        row = dict(
            panel=vals,
            increasing=all(x < y for x, y in zip(vals, vals[1:])),
            first=fmean(readings[5]),
            end=fmean(readings[6]),
            parent=fmean(readings[8]),
        )
        if name != "local48":
            row["cap"] = fmean(readings[7])
        row.update(raw["movements"][name])
        results[name] = row
        if p["panel"][0] != data["base"]["panel"][0]:
            raise ValueError("Inconsistent initial state")
        if name in ("private", "fork", "base", "local48"):
            if any(r != data["base"]["panel"][0] for r in p["panel"]):
                raise ValueError("Private update leaked into panel")
    contrasts = {}
    for a, b in PAIRS:
        modes = ["new", "end", "cap"] if "local48" not in (a, b) else ["new", "end"]
        contrasts[a + "-" + b] = {k: contrast(table[a][k], table[b][k]) for k in modes}

    # Diagnostic only. Preserve each history's count of promotions, and randomize
    # their locations within the actual set of pending writes of that history.
    histories = raw["probation_shadow"]
    if len(histories) != 80:
        raise ValueError("Missing shadow")
    n_pending = n_share = 0
    better = worse = inform = 0
    actual = []
    expected = []
    for run, h in enumerate(histories):
        fold = run // 16
        keys = list(range(fold, 55, 5))
        p = len(h)
        k = sum(trial[0] for trial in h)
        if not 0 <= k <= p or p > 43:
            raise ValueError("Invalid promotion count")
        n_pending += p
        n_share += k
        if 0 < k < p:
            inform += 1
        per_key = []
        for i, task in enumerate(keys):
            if not sizes[task]:
                continue
            gains = [trial[i + 1] for trial in h]
            if any(abs(x) > sizes[task] for x in gains):
                raise ValueError("Invalid trial gain")
            yes = sum(value * trial[0] for value, trial in zip(gains, h, strict=True))
            avg = sum(gains) * k / p if p else 0.0
            per_key.append((yes * 100 / sizes[task], avg * 100 / sizes[task]))
        if not per_key:
            raise ValueError("Empty panel")
        actual.append(fmean(x[0] for x in per_key))
        expected.append(fmean(x[1] for x in per_key))
        better += actual[-1] > expected[-1] + 1e-10
        worse += actual[-1] < expected[-1] - 1e-10
    diagnostic = dict(
        pending=n_pending,
        shared=n_share,
        informative=inform,
        actual=fmean(actual),
        matched=fmean(expected),
        difference=fmean(signed_rows(actual, expected)),
        better=better,
        worse=worse,
        tied=80 - better - worse,
    )
    if (
        len(selected) == 55
        and abs(diagnostic["actual"] - contrasts["probation-base"]["new"]["delta"])
        > 1e-8
    ):
        raise ValueError("Realized admissions do not telescope to final transfer")
    return clean(dict(results=results, contrasts=contrasts, diagnostic=diagnostic))
