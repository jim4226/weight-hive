"""Aggregated exam accounting and exactly reproducible subject-level intervals (stdlib)."""

from __future__ import annotations

from functools import lru_cache
from statistics import fmean
import random

SIZE = 40
SUBJECTS = 21
RUNS = 80
DRAWS = 10_000
SEED = 254431


@lru_cache(maxsize=1)
def draws():
    rng = random.Random(SEED)
    return tuple(
        tuple(rng.randrange(SUBJECTS) for _ in range(SUBJECTS)) for _ in range(DRAWS)
    )


@lru_cache(maxsize=256)
def interval(items):
    if len(items) != SUBJECTS:
        raise ValueError("Missing subject")
    # Linear interpolation at (DRAWS-1)*p for p = 0.025 and 0.975.
    values = sorted(sum(items[i] for i in draw) for draw in draws())

    def pick(n):
        q, rem = divmod((len(values) - 1) * n, 40)
        return (values[q] * (40 - rem) + values[q + 1] * rem) / (40 * SUBJECTS)

    return (pick(1), pick(39))


def paired(diff, n):
    return dict(
        delta=round(100 * fmean(diff) / n, 8),
        interval=[round(100 * x / n, 8) for x in interval(tuple(diff))],
        better=sum(x > 0 for x in diff),
        tied=diff.count(0),
        worse=sum(x < 0 for x in diff),
    )


def audit(row, n, classes):
    if (
        not isinstance(row, list)
        or len(row) != 8
        or any(type(v) is not int for v in row)
    ):
        raise ValueError("Invalid count")
    base, *_, end, fixed, lost, changed = row
    if not all(0 <= v <= n for v in row) or base % RUNS:
        raise ValueError("Counts outside range")
    if end - base != fixed - lost or fixed > n - base or lost > base:
        raise ValueError("Endpoint mismatch")
    if fixed + lost > changed or changed > lost + n - base:
        raise ValueError("Inconsistent churn")
    if classes == 2 and changed != fixed + lost:
        raise ValueError("Impossible switch in binary task")


def aggregate(counts):
    out = {}
    starts = {}
    for tag, by_format in counts.items():
        arm = {}
        deltas = {}
        if set(by_format) != {"AB", "BA", "CD", "CD*", "ABCD"}:
            raise ValueError("Missing answer format")
        for code, scores in by_format.items():
            size = len(code.rstrip("*"))
            cell = {}
            if set(scores) != {"single", "consensus"}:
                raise ValueError("Expected both decisions")
            for rule, rows in scores.items():
                n = SIZE * RUNS * (size if rule == "single" else 1)
                if len(rows) != SUBJECTS:
                    raise ValueError("Wrong number of subjects")
                for i, row in enumerate(rows):
                    audit(row, n, size)
                    k = (i, rule, code.strip("*"))
                    if starts.setdefault(k, row[0]) != row[0]:
                        raise ValueError("Mismatched unedited answers")
                d = [r[4] - r[0] for r in rows]
                cols = [round(100 * fmean(c) / n, 8) for c in zip(*rows)]
                cell[rule] = dict(
                    accuracy=cols[:5],
                    improved=cols[5],
                    harmed=cols[6],
                    changed=cols[7],
                    end=paired(d, n),
                )
                deltas[code, rule] = d
            arm[code] = cell
        for code in ("BA", "CD", "CD*"):
            arm["AB minus " + code] = {}
            for rule, denominator in (
                ("single", SIZE * RUNS * 2),
                ("consensus", SIZE * RUNS),
            ):
                diff = [
                    x - y
                    for x, y in zip(deltas["AB", rule], deltas[code, rule], strict=True)
                ]
                arm["AB minus " + code][rule] = paired(diff, denominator)
        out[tag] = arm
    if not out:
        raise ValueError("No records")
    return out


def behavior(patterns, counts):
    """Four-presentation patterns. Last count is number correct in mixed cases."""
    out = {}
    if set(patterns) != {"base", *counts}:
        raise ValueError("Incomplete set of behavior counts")
    n = SIZE * RUNS
    for tag, rows in patterns.items():
        if len(rows) != SUBJECTS:
            raise ValueError("Missing responses")
        arm = tag if tag != "base" else next(iter(counts))
        t = 4 if tag != "base" else 0
        for s, row in enumerate(rows):
            if len(row) != 6 or any(type(z) is not int or z < 0 for z in row):
                raise ValueError("Invalid patterns")
            yes, no, letter, slot, other, mixed = row
            if sum(row[:5]) != n or not other <= mixed <= 3 * other:
                raise ValueError("Invalid partition")
            total = 4 * yes + 2 * (letter + slot) + mixed
            if total != sum(counts[arm][code]["single"][s][t] for code in ("AB", "BA")):
                raise ValueError("Pattern accuracy mismatch")
        transformed = [round(100 * fmean(col) / n, 8) for col in zip(*rows)]
        out[tag] = dict(
            right=transformed[0],
            wrong=transformed[1],
            letter=transformed[2],
            slot=transformed[3],
            mixed=transformed[4],
            mixed_correct_pp=transformed[5] / 4,
        )
    return out
