"""Task-weighted specialist retrieval results from public counts. Standard library only."""

from __future__ import annotations

import random
import re
from functools import cache
from statistics import fmean

NAMES = ("base", "key", "near", "gate", "body", "body_gate")
MODELS = ("qwen", "smol", "large")
TASKS = 55


def check(ok, message):
    if not ok:
        raise ValueError(message)


def overlaps(n, base, key, nearest, gate):
    """Bit i means both base and key can be correct on exactly i observations.

    A gate uses nearest on calls and base elsewhere. A right ID requires nearest
    and key to agree. Both retrieval methods must admit the same base/key table.
    """
    hits, _, right = nearest
    gated, calls, kept_right = gate
    rejected = n - calls
    if not (0 <= kept_right <= min(calls, right) and right - kept_right <= rejected):
        return 0

    # With x nearest hits on calls, rejected hits are hits-x for nearest and
    # gated-x for base. Therefore base has base-gated+x hits on calls.
    gap = base - gated
    lo = max(0, hits - rejected, gated - rejected, -gap)
    hi = min(calls, hits, gated, calls - gap)
    if lo > hi:
        return 0
    if not right:
        # With no correct IDs the key's hits are unconstrained by routing.
        return (1 << (min(base, key) + 1)) - (1 << max(0, base + key - n))

    # Shift is key hits minus nearest hits on calls. Differences on each
    # side of the gate cannot outnumber the wrong IDs on that side.
    wrong_in = calls - kept_right
    wrong_out = rejected - (right - kept_right)
    key_lo, key_hi = max(0, key - rejected), min(calls, key)
    first = max(-wrong_in, key - hits - wrong_out, key_lo - hi)
    last = min(wrong_in, key - hits + wrong_out, key_hi - lo)
    left, right_end = calls - gap, gated + key - rejected
    possible = 0
    for shift in range(first, last + 1):
        # In each group with size m and hit totals a,b, the overlap can
        # range from max(0,a+b-m) to min(a,b). For fixed shift the summed
        # upper bound is constant. The lower bound is smallest when 2x+shift
        # is between the two breakpoints, or as close as possible.
        low, high = max(lo, key_lo - shift), min(hi, key_hi - shift)
        target = (left - shift + int(right_end > left)) // 2
        s = 2 * min(high, max(low, target)) + shift
        minimum = max(0, s - left) + max(0, right_end - s)
        maximum = min(gap, shift) + min(gated, key - shift)
        possible |= (1 << (maximum + 1)) - (1 << minimum)
    return possible


def validate_group(group, n, seen):
    check(type(group) is list and len(group) == len(NAMES), "Wrong methods")
    for cell in group:
        check(
            type(cell) is list
            and len(cell) == 3
            and all(type(v) is int and 0 <= v <= n for v in cell)
            and cell[2] <= cell[1]
            and (seen or cell[2] == 0),
            "Invalid hit, call or correct routing count",
        )
    base, key, near, gate, body, body_gate = group
    check(base[1:] == [0, 0], "Frozen model called a specialist")
    check(key[1:] == [n, n] if seen else key == base, "Invalid exact lookup")
    check(near[1] == body[1] == n, "Nearest lookup abstained")
    check(
        all(v % 2 == 0 for cell in (body, body_gate) for v in cell[1:]),
        "Body retrieval must be identical across both displays",
    )
    lm = overlaps(n, base[0], key[0], near, gate)
    text = overlaps(n, base[0], key[0], body, body_gate)
    check(lm & text, "Incompatible gate, fallback or right-ID results")


def validate(raw):
    check(
        type(raw) is dict
        and set(raw) == {"model", "commitment", "sizes", "rows"}
        and raw["model"] in MODELS
        and type(raw["commitment"]) is str
        and re.fullmatch("[0-9a-f]{64}", raw["commitment"]),
        "Invalid forecast identity",
    )
    sizes = raw["sizes"]
    check(
        type(sizes) is list
        and type(raw["rows"]) is list
        and len(sizes) == len(raw["rows"]) == TASKS
        and all(type(w) is int and 16 <= w <= 32 and w % 2 == 0 for w in sizes)
        and sum(sizes) == 1746,
        "Invalid task widths",
    )
    for w, row in zip(sizes, raw["rows"], strict=True):
        check(
            type(row) is dict
            and set(row) == {"new", "return"}
            and type(row["new"]) is list
            and len(row["new"]) == 4,
            "Missing checkpoint or return",
        )
        for group in row["new"]:
            validate_group(group, 16 * w, False)
        validate_group(row["return"], 64 * w, True)
        check(
            all(4 * group[0][0] == row["return"][0][0] for group in row["new"]),
            "Frozen accuracy changed",
        )


@cache
def draws():
    rng = random.Random(72271)
    return [rng.choices(range(TASKS), k=TASKS) for _ in range(10000)]


def contrast(a, b):
    differences = [x - y for x, y in zip(a, b, strict=True)]
    samples = sorted(fmean(map(differences.__getitem__, idx)) for idx in draws())

    def percentile(p):
        pos = (len(samples) - 1) * p
        i = int(pos)
        return round(samples[i] + (pos - i) * (samples[i + 1] - samples[i]), 4)

    return {
        "delta": round(fmean(differences), 4),
        "interval": [percentile(0.025), percentile(0.975)],
    }


def scores(raw):
    validate(raw)

    def vector(i, step=None, column=0):
        visits = 64 if step is None else 16
        return [
            100 * (row["return"] if step is None else row["new"][step])[i][column] / (visits * w)
            for row, w in zip(raw["rows"], raw["sizes"], strict=True)
        ]

    def mean(v):
        return round(fmean(v), 4)

    methods = {}
    for i, name in enumerate(NAMES):
        panel = [vector(i, step) for step in range(4)]
        end = vector(i)
        methods[name] = {
            "new": [mean(v) for v in panel],
            "return": mean(end),
            "new_call": mean(vector(i, 3, 1)),
            "return_call": mean(vector(i, column=1)),
            "return_right": mean(vector(i, column=2)),
            "new_vs_base": contrast(panel[-1], vector(0, 3)),
            "return_vs_base": contrast(end, vector(0)),
            "return_vs_key": contrast(end, vector(1)),
        }
    return {"methods": methods}
