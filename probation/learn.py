"""Delayed commitment to shared weights. This module accepts practice blocks only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prospect import stream
from prospect.edit import propose
from prospect.stream import FORK, KEEP, SHARE
from prospect.teacher import Student

POLICIES = (
    "checked",
    "rescue",
    "wait",
    "probation",
    "private",
    "count",
    "student",
    "future",
)
DELAY = ("wait", "probation", "count", "student", "future")
CONTROLS = ("base", "fork", "local48")
NAMES = POLICIES + CONTROLS
CAP = 16


def audit_action(policy, suggestion, audit):
    if policy not in POLICIES or suggestion not in (KEEP, SHARE, FORK):
        raise ValueError("Invalid policy or suggestion")
    if policy == "checked":
        return audit.accept(suggestion)
    if suggestion == KEEP or audit.new_edit <= audit.new_parent:
        return KEEP
    if suggestion == FORK or policy == "private" or audit.past_parent > audit.past_edit:
        return FORK
    return SHARE


def promote(policy, current, candidate):
    if policy not in DELAY:
        raise ValueError("Expected a delayed policy")
    return policy == "wait" or candidate > current


def lesson(policy, audit, current, candidate):
    keep, share, fork = audit.scores()
    if policy == "future":
        return (keep + current, share + candidate, fork + current)
    if policy != "student":
        raise ValueError("No online training for this policy")
    return (keep, share, fork)


def serving_set(gains, cap=CAP):
    """Restrict final *deployment* only. Input values are (practice gain, time)."""
    return set(sorted(gains, key=lambda t: (-gains[t][0], gains[t][1]))[:cap])


def gain(check, challenge):
    return check.new_edit - check.new_parent + challenge.new_edit - challenge.new_parent


@dataclass
class Trace:
    # parents[t] is before t+1 arrives. Pre-promotion, including the final checkpoint.
    parents: list
    clones: dict
    admissions: dict
    paths: np.ndarray
    ranks: dict


def learn(policy, x, y, order, replays, j, limit, budget, voter):
    """Each task can be accessed for the first time only at the top of its own iteration."""
    if (
        policy not in POLICIES
        or not order
        or len(set(order)) != len(order)
        or len(replays) != len(order)
        or set(x) != set(order)
        or set(y) != set(order)
        or j not in (0, 1)
    ):
        raise ValueError("Invalid schedule, policy or practice keys")
    if policy in ("student", "future"):
        voter = Student(voter, budget)
    delay = policy in DELAY
    u = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
    parents, clones, trials, ranks = [u], {}, {}, {}
    # token choice, initial scope, 4 comparison + 4 audit counts, terminal scope,
    # next practice counts (-1 if unused). Store no individual practice labels.
    rows = np.full((len(order), 13), -1, dtype=np.int16)
    v = audit = None
    for t, key in enumerate(order):
        if (
            x[key].score.shape != (2, 48)
            or y[key].shape != (48,)
            or any(k not in order[:t] or not 0 <= row < 16 for k, row in replays[t])
        ):
            raise ValueError("Practice only; replay must use earlier tasks")
        fit, truth = x[key].part(slice(0, 16)), y[key][:16]
        if t and delay:
            if v is None or audit is None:
                raise RuntimeError("No preceding offer")
            # A single unresolved offer at most. No later movement since it was proposed.
            pending = rows[t - 1, 1] == SHARE
            if pending or policy == "future":
                current = stream.counts(fit, u, j, truth)
                candidate = stream.counts(fit, v, j, truth)
                rows[t - 1, 11:] = current, candidate
            else:
                current = candidate = 0
            if policy in ("student", "future"):
                voter.learn(lesson(policy, audit, current, candidate))
            if pending:
                old = order[t - 1]
                trials[t - 1] = (u, v)
                if promote(policy, current, candidate):
                    u = clones.pop(old)
                    del ranks[old]
                    rows[t - 1, 10] = SHARE

        v = propose(fit, truth, u, j, limit)
        probe = stream.check(key, 16, x, y, u, v, clones, replays[t], j)
        if policy == "count":
            choice = int(np.argmax(probe.scores()))
        else:
            choice = voter.choose(u, probe.scores())
        audit = stream.check(key, 32, x, y, u, v, clones, replays[t], j)
        decision = audit_action(policy, choice, audit)
        if decision == SHARE and not delay:
            u = v
            final = SHARE
        elif decision != KEEP:
            clones[key] = v
            final = FORK
            ranks[key] = gain(probe, audit), t
        else:
            final = KEEP
        rows[t, :11] = [
            choice,
            decision,
            *vars(probe).values(),
            *vars(audit).values(),
            final,
        ]
        parents.append(u)
    return Trace(parents, clones, trials, rows, ranks)
