"""Placement policies for the one-word study. Only practice examples enter here."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

KEEP, SHARE, FORK = range(3)
ARMS = ("base", "checked", "count", "share", "local", "all", "examples", "unchecked")
BLOCK = 16
FOLDS = SEEDS = 4
CHECKS = (0, 3, 6, 9, 12)


def schedules():
    for fold in range(FOLDS):
        for seed in range(SEEDS):
            train = [d for d in range(16) if d % FOLDS != fold]
            order = sorted(
                train,
                key=lambda d: sha256(
                    f"WH-fieldtest-{fold}-{seed}-{d}".encode("ascii")
                ).digest(),
            )
            yield fold, seed, order


def old_keys(order, step, fold, seed):
    pairs = [(d, p) for d in order[:step] for p in range(BLOCK)]

    def rank(pair):
        d, p = pair
        return sha256(f"replay:{fold}:{seed}:{step}:{d}:{p}".encode()).digest()

    return sorted(pairs, key=rank)[:BLOCK]


@dataclass(frozen=True, eq=False)
class State:
    """Factors in row-major form. The matrix added to the parent is left.T @ right."""

    left: np.ndarray
    right: np.ndarray

    def apply(self, z, r):
        if self.left.size == 0:
            return np.asarray(r, dtype=np.float64)
        return r + (z @ self.right.T) @ self.left

    def norm(self):
        gram = (self.left @ self.left.T) * (self.right @ self.right.T)
        return float(np.sqrt(max(0.0, float(gram.sum()))))


def empty(h, width):
    return State(np.empty((0, h)), np.empty((0, width)))


def advance(state, x, g, margin, limit):
    """Take the top singular term of a ridge update without forming a huge matrix."""
    x, g, margin = (np.asarray(t, dtype=np.float64) for t in (x, g, margin))
    if (
        x.shape != (BLOCK, state.right.shape[1])
        or g.shape != (BLOCK, state.left.shape[1])
        or margin.shape != (BLOCK,)
        or not np.isfinite(limit)
        or limit <= 0
        or not all(np.isfinite(t).all() for t in (x, g, margin))
    ):
        raise ValueError("Invalid fit")
    gram = (g @ g.T) * (x @ x.T)
    reg = 0.01 * gram.trace() / BLOCK
    if not np.isfinite(reg) or reg <= 0:
        raise ArithmeticError("Empty feature direction")
    dual = np.linalg.solve(gram + reg * np.eye(BLOCK), np.maximum(2.0 - margin, 0.0))
    # The unconstrained update is G^T diag(dual) X. Orthogonal factors
    # leave the nonzero singular values unchanged.
    qg, rg = np.linalg.qr(g.T)
    qx, rx = np.linalg.qr(x.T)
    u, s, vh = np.linalg.svd((rg * dual) @ rx.T, full_matrices=False)
    left = np.vstack((state.left, (qg @ u[:, 0]) * s[0]))
    right = np.vstack((state.right, qx @ vh[0]))
    result = State(left, right)
    norm = result.norm()
    if not np.isfinite(norm):
        raise ArithmeticError("Unstable matrix update")
    if norm > limit:
        result = State(left * (limit / norm), right)
    return result


def scores(report):
    before, after, old_keep, old_share, old_fork = report
    return before + old_keep, after + old_share, after + old_fork


def deploy(policy, vote, audit):
    if policy not in ("count", "checked") or vote == KEEP:
        return vote
    before, after, *old = audit
    return vote if after > before and old[vote] >= old[0] else KEEP


@dataclass
class History:
    states: list[State]
    bank: dict[int, State]
    trace: list[list[int]]


def report(before, after, previous, updated, hits, keys, bank, cap):
    """Both blocks have the same replay positions but distinct observations."""
    if len(keys) != len(previous[0]) or len(keys) != len(updated[0]):
        raise ValueError("Invalid replay alignment")
    oldest = next(iter(bank)) if len(bank) == cap else None
    result = []
    for i in range(2):
        keep = previous[i].copy()
        share = updated[i].copy()
        fork = previous[i].copy()
        for j, (d, p) in enumerate(keys):
            if d in bank:
                keep[j] = share[j] = hits[d][i, p]
                if d != oldest:
                    fork[j] = hits[d][i, p]
        result.append([int(t.sum()) for t in (before[i], after[i], keep, share, fork)])
    return result


def play(learner, policy, fold, seed, order):
    """No access to held examples, their answers, or future domain features."""
    if policy not in ARMS or policy in ("base", "examples"):
        raise ValueError("Not a weight policy")
    states = [learner.initial]
    trace = []
    bank, hits = {}, {}
    cap = 12 if policy == "all" else 4
    for step, key in enumerate(order):
        parent = states[-1]
        candidate = learner.fit(parent, key)
        replay = old_keys(order, step, fold, seed)
        before, previous = learner.hits(parent, key, replay)
        after, updated = learner.hits(candidate, key, replay)
        probe, audit = report(before, after, previous, updated, hits, replay, bank, cap)
        options = scores(probe)
        if policy == "count":
            suggestion = int(np.argmax(options))
        elif policy == "share":
            suggestion = SHARE
        elif policy in ("local", "all"):
            suggestion = FORK
        else:
            suggestion = learner.choose(parent, options)
        if suggestion not in (KEEP, SHARE, FORK):
            raise ValueError("Unknown vote")
        action = deploy(policy, suggestion, audit)
        trace.append([suggestion, action, *probe, *audit])
        if action == FORK:
            if len(bank) == cap:
                evicted = next(iter(bank))
                del bank[evicted], hits[evicted]
            bank[key], hits[key] = candidate, after.copy()
        states.append(candidate if action == SHARE else parent)
    return History(states, bank, trace)
