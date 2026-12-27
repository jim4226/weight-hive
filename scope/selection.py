"""Decide which output columns to merge, which to call and which to suppress."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .edits import Batch, Head, Program, corrections, evaluate_deltas, indices

SKIP, SHARED, SPECIALIST = range(3)
SCALES = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
STRENGTHS = (0.005, 0.01, 0.025, 0.05, 0.125, 0.25, 0.5, 1.0, 4.0)
N_CONTEXTS = 4
NONE = "off"
ALL = "full"


def targets(anchor):
    """Simulated dispatcher. Labels are ordered solely by base-set counts, then ID."""
    order = np.argsort(-anchor.sum(axis=0), kind="stable")
    if len(order) < 32:
        raise ValueError("Requires 32 or more action codes")
    maps = np.tile(np.arange(len(order)), (N_CONTEXTS, 1))
    # Four frequent labels per block. Shuffle the roles, without using later frequencies.
    ids = np.random.default_rng(1917).permutation(order[:32])
    for block in ids[:12].reshape(3, 4):
        maps[:, block] = np.roll(block, 1)
    for block in ids[12:].reshape(5, 4):
        for locale in range(N_CONTEXTS):
            maps[locale, block] = np.roll(block, locale)
    return maps


def dispatch(y, region, table):
    n = y.shape[1]
    if table.shape[1] != n or not (np.sort(table, axis=1) == np.arange(n)).all():
        raise ValueError("Not a dispatch permutation")
    return np.eye(n)[table[indices(region, len(table)), y.argmax(1)]]


def hit(scores, y):
    return int((scores.argmax(1) == y.argmax(1)).sum())


def top_margin(scores):
    v = np.partition(scores, -2, axis=1)[:, -2:]
    return v[:, 1] - v[:, 0]


@dataclass(frozen=True)
class Offers:
    base: np.ndarray
    shared: np.ndarray
    local: np.ndarray

    @classmethod
    def get(cls, head, inputs, bank):
        return cls(head(inputs.x), *evaluate_deltas(inputs.z, inputs.group, bank))

    def scores(self, share, call):
        return self.base + self.shared * share + self.local * call


def tune_pair(offers, y):
    """Independently scale unconditional strategies on past requests."""
    return tuple(
        max(SCALES, key=lambda k: hit(offers.base + k * d, y))
        for d in (offers.shared, offers.local)
    )


def losses(scores, y, loss):
    # Score each output column on ALL requests, including its false positives.
    if loss == "squared":
        return np.square(scores - y).sum(axis=0)
    if loss == "softmax":
        a = scores * 24
        a -= a.max(axis=1, keepdims=True)
        prob = np.exp(a)
        prob /= prob.sum(axis=1, keepdims=True)
        return np.square(prob - y).sum(axis=0)
    raise ValueError("Unknown risk")


def choose(guard, y, gains, loss, prior):
    """A decision for each class. A pooled prior limits rare-column decisions."""
    if prior < 0:
        raise ValueError("Prior must be nonnegative")
    options = [guard.base, guard.scores(gains[0], 0), guard.scores(0, gains[1])]
    risk = np.stack([losses(s, y, loss) for s in options])
    pooled = risk.mean(axis=1, keepdims=True)
    return (risk + prior * pooled).argmin(axis=0)


def factors(picks, scales):
    return (picks == SHARED) * scales[0], (picks == SPECIALIST) * scales[1]


def request(scores, cutoff):
    if cutoff == ALL:
        return np.ones(len(scores), dtype=bool)
    if cutoff == NONE:
        return np.zeros(len(scores), dtype=bool)
    return top_margin(scores) <= cutoff


@dataclass(frozen=True)
class Decision:
    shared: np.ndarray
    local: np.ndarray
    cutoff: str | float = ALL

    def apply(self, offers):
        plain = offers.scores(self.shared, 0.0)
        calls = request(plain, self.cutoff) & bool(np.any(self.local))
        return plain + calls[:, None] * offers.local * self.local, calls

    def compile(self, bank):
        return Program.compile(bank, self.shared, self.local)

    def threshold(self):
        if self.cutoff == ALL:
            return np.inf
        if self.cutoff == NONE:
            return -np.inf
        return float(self.cutoff)

    def record(self):
        return dict(shared=self.shared.tolist(), local=self.local.tolist(), cutoff=self.cutoff)

    @classmethod
    def parse(cls, p):
        return cls(np.array(p["shared"]), np.array(p["local"]), p["cutoff"])


def candidate_scores(head: Head, write: Batch, guard: Batch, tune: Batch):
    """Independent of the final test. Fit one bank on write and select it on guard."""
    records = []
    best = None
    for joint in (False, True):
        for reg in STRENGTHS:
            bank = corrections(head, write, N_CONTEXTS, reg, joint)
            g = Offers.get(head, guard, bank)
            scales = tune_pair(g, guard.y)
            right = [hit(g.scores(scales[0], 0), guard.y), hit(g.scores(0, scales[1]), guard.y)]
            quality = sum(right)
            row = dict(reg=reg, joint=joint, gains=list(scales), correct=right)
            records.append(row)
            if best is None or quality > best[0]:
                best = quality, row, g, bank
    _, config, g, bank = best
    return records, config, g, Offers.get(head, tune, bank)


def select(g, t, guard_y, tune_y, gains):
    """Pick a placement rule on tune. Equal accuracy favors fewer tool calls."""
    z = np.zeros(g.base.shape[1])
    policies = {
        "base": Decision(z, z, NONE),
        "merge": Decision(z + gains[0], z, NONE),
        "call": Decision(z, z + gains[1]),
        "merge_unit": Decision(z + 1, z, NONE),
        "call_unit": Decision(z, z + 1),
    }
    # A uniform compromise with no label-specific choices.
    a = max(
        (0, 0.25, 0.50, 0.75, 1.0),
        key=lambda c: hit(t.scores(gains[0] * (1 - c), gains[1] * c), tune_y),
    )
    policies["blend"] = Decision(z + gains[0] * (1 - a), z + gains[1] * a)

    candidates, best = [], None
    for loss in ("squared", "softmax"):
        for prior in (0.0, 0.125, 0.5, 2.0):
            choice = choose(g, guard_y, gains, loss, prior)
            merge, tool = factors(choice, gains)
            margin = top_margin(g.scores(merge, 0))
            for q in (0.25, 0.5, 0.75, 1.0):
                cutoff = ALL if q == 1 else float(np.quantile(margin, q))
                decision = Decision(merge, tool, cutoff)
                scores, calls = decision.apply(t)
                order = (hit(scores, tune_y), -int(calls.sum()))
                row = dict(loss=loss, prior=prior, q=q, correct=order[0], calls=-order[1])
                candidates.append(row)
                if best is None or order > best[0]:
                    best = order, decision, choice, row

    _, primary, picks, params = best
    policies["learned"] = primary
    policies["all_calls"] = Decision(primary.shared, primary.local)
    policies["no_tools"] = Decision(primary.shared, z, NONE)
    # Same gain pair and same number of columns of each type, random assignment.
    shuffled = np.random.default_rng(7721).permutation(picks)
    policies["shuffled"] = Decision(*factors(shuffled, gains), primary.cutoff)
    return policies, candidates, params, picks
