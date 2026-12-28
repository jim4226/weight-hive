"""Validate public dialogue counts and estimate paired changes across domains."""

from __future__ import annotations

import random
from functools import lru_cache
from hashlib import sha256

POLICIES = (
    "base",
    "checked",
    "count",
    "share",
    "local",
    "all",
    "examples",
    "unchecked",
)
FIXED = {"share": 1, "local": 2, "all": 2}
DOMAINS = 16
QUESTIONS = 32
DRAWS = 10_000
SEED = 92572


def domain_order(fold, seed):
    def priority(d):
        return sha256(f"WH-fieldtest-{fold}-{seed}-{d}".encode("ascii")).digest()

    return sorted((d for d in range(DOMAINS) if d % 4 != fold), key=priority)


def _fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise ValueError("Expected exactly " + ", ".join(names))


def _counts(values, shape, maximum):
    if not shape:
        if type(values) is not int or not 0 <= values <= maximum:
            raise ValueError("Invalid integer count")
        return
    if not isinstance(values, list) or len(values) != shape[0]:
        raise ValueError("Invalid count dimensions")
    for item in values:
        _counts(item, shape[1:], maximum)


def _check_decision(tag, t, row):
    vote, action = row[:2]
    probe, audit = row[2:7], row[7:12]
    if vote > 2 or action > 2:
        raise ValueError("Invalid action")
    if t == 0 and any(probe[2:] + audit[2:]):
        raise ValueError("Replay used before the first domain")
    if tag in FIXED and vote != FIXED[tag]:
        raise ValueError("Fixed policy changed its vote")
    if tag == "count":
        before, after, keep, share, fork = probe
        menu = (before + keep, after + share, after + fork)
        if vote != menu.index(max(menu)):
            raise ValueError("Count policy did not choose the first maximum")
    expected = vote
    if tag in ("checked", "count"):
        before, after, *previous = audit
        if after <= before or previous[vote] < previous[0]:
            expected = 0
    if action != expected:
        raise ValueError("Deployment disagrees with the vote or veto")


def _controls(policies, panel, order, reference):
    for j in range(2):
        base = policies["base"]["end"][j]
        cold = policies["base"]["new"][j][0]
        for domains, hits in ((panel, cold), (order, base)):
            for d, count in zip(domains, hits, strict=True):
                if reference.setdefault((j, d), count) != count:
                    raise ValueError("Frozen domain scores changed across histories")
        local = policies["local"]["end"][j]
        if local[:8] != base[:8] or policies["examples"]["end"][j][:8] != base[:8]:
            raise ValueError("An evicted control changed a return")
        if local[8:] != policies["all"]["end"][j][8:]:
            raise ValueError("Retained and unlimited specialists disagree")


@lru_cache(maxsize=1)
def _draws():
    rng = random.Random(SEED)
    return tuple(tuple(rng.choices(range(DOMAINS), k=DOMAINS)) for _ in range(DRAWS))


@lru_cache(maxsize=256)
def _estimate(delta, denominator):
    # Keep integer counts until the final conversion to percentage points.
    sums = sorted(sum(map(delta.__getitem__, sample)) for sample in _draws())
    total = DOMAINS * denominator

    def quantile(n):
        # Linear interpolation at (DRAWS - 1) times n/40.
        q, r = divmod((DRAWS - 1) * n, 40)
        value = (40 - r) * sums[q] + r * sums[q + 1]
        return round(100 * value / (40 * total), 5)

    return round(100 * sum(delta) / total, 5), quantile(1), quantile(39)


def _subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _contrast(a, b, visits):
    point, lo, hi = _estimate(_subtract(a, b), visits * QUESTIONS)
    return {"delta": point, "interval": [lo, hi]}


def _accuracy(counts, visits):
    return round(100 * sum(counts) / (DOMAINS * visits * QUESTIONS), 5)


class _Arm:
    def __init__(self):
        self.new = [[[0] * DOMAINS for _ in range(5)] for _ in range(2)]
        self.end = [[0] * DOMAINS for _ in range(2)]
        self.votes = [0, 0, 0]
        self.actions = [0, 0, 0]
        self.saved = 0

    def add(self, tag, arm, base, panel, order):
        _fields(arm, ("new", "end", "trace"))
        _counts(arm["new"], (2, 5, 4), QUESTIONS)
        _counts(arm["end"], (2, 12), QUESTIONS)
        trace = arm["trace"]
        _counts(trace, (0 if tag in ("base", "examples") else 12, 12), 16)
        copies = 0
        for t, row in enumerate(trace):
            _check_decision(tag, t, row)
            self.votes[row[0]] += 1
            self.actions[row[1]] += 1
            copies += int(row[1] == 2)
        for j in range(2):
            initial = base["new"][j][0]
            for t, row in enumerate(arm["new"][j]):
                if t == 0 and row != initial:
                    raise ValueError("Inconsistent starting panel")
                if (
                    t
                    and not any(r[1] == 1 for r in trace[3 * (t - 1) : 3 * t])
                    and row != arm["new"][j][t - 1]
                ):
                    raise ValueError("Panel changed without a shared write")
                for d, count in zip(panel, row, strict=True):
                    self.new[j][t][d] += count
            for d, count in zip(order, arm["end"][j], strict=True):
                self.end[j][d] += count
        # Each encountered domain occurs once. FIFO eviction affects which
        # copies survive, while occupancy depends only on the number written.
        self.saved += min(copies, 12 if tag == "all" else 4)

    def report(self, base, count, local):
        def new_vs(other):
            return [_contrast(self.new[j][-1], other.new[j][-1], 4) for j in range(2)]

        def end_vs(other):
            return [_contrast(self.end[j], other.end[j], 12) for j in range(2)]

        gap = _subtract(self.end[1], self.end[0])
        base_gap = _subtract(base.end[1], base.end[0])
        return {
            "new": [[_accuracy(row, 4) for row in display] for display in self.new],
            "end": [_accuracy(row, 12) for row in self.end],
            "saved": round(self.saved / 16, 5),
            "actions": self.actions,
            "votes": self.votes,
            "new_vs_base": new_vs(base),
            "end_vs_base": end_vs(base),
            "new_vs_count": new_vs(count),
            "end_vs_count": end_vs(count),
            "end_vs_local": end_vs(local),
            "end_reworded_minus_original": _contrast(self.end[1], self.end[0], 12),
            "end_gap_shift_vs_base": _contrast(gap, base_gap, 12),
        }


def summarize(records):
    """Average four panel and twelve return runs per domain, then weight domains equally."""
    if not isinstance(records, list) or len(records) != 16:
        raise ValueError("Expected the complete 4 by 4 schedule")
    seen = set()
    reference = {}
    arms = {tag: _Arm() for tag in POLICIES}
    for run in records:
        _fields(run, ("fold", "seed", "order", "policies"))
        fold, seed, order = run["fold"], run["seed"], run["order"]
        if any(type(n) is not int or n not in range(4) for n in (fold, seed)):
            raise ValueError("Unknown fold or seed")
        if (fold, seed) in seen:
            raise ValueError("Repeated fold and seed")
        seen.add((fold, seed))
        _counts(order, (12,), DOMAINS - 1)
        if order != domain_order(fold, seed):
            raise ValueError("Incorrect domain order")
        panel = range(fold, DOMAINS, 4)
        policies = run["policies"]
        _fields(policies, POLICIES)
        for tag, arm in arms.items():
            arm.add(tag, policies[tag], policies["base"], panel, order)
        _controls(policies, panel, order, reference)
    return {
        tag: arm.report(arms["base"], arms["count"], arms["local"])
        for tag, arm in arms.items()
    }
