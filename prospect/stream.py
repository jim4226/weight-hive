"""Adaptation only. The caller supplies 48 practice examples, never final questions."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .edit import Views, propose
from .plan import MODEL_VOTES, TRAJECTORIES, random_action

KEEP, SHARE, FORK = range(3)


def proxy(view, u):
    """Self-label from two readings in opposite orders, in canonical coordinates."""
    return (view.margin(u, 0) > view.margin(u, 1)).astype("uint8")


def counts(view, u, j, labels):
    correct = view.consistency(u) if labels is None else view.response(u, j) == labels
    return int(correct.sum())


@dataclass(frozen=True)
class Report:
    new_parent: int
    new_edit: int
    past_parent: int
    past_edit: int

    def scores(self):
        return (
            self.new_parent + self.past_parent,
            self.new_edit + self.past_edit,
            self.new_edit + self.past_parent,
        )

    def accept(self, move):
        if self.new_edit <= self.new_parent:
            return KEEP
        if move == SHARE and self.past_edit < self.past_parent:
            return KEEP
        return move


def batch(past, views, labels, start):
    """Gather a small replay batch without reading any final example."""
    x = np.stack([views[i].x[:, start + k] for i, k in past], axis=1)
    m = np.stack([views[i].score[:, start + k] for i, k in past], axis=1)
    y = None if labels is None else np.array([labels[i][start + k] for i, k in past])
    return Views(x, m), y


def check(i, start, views, labels, u, v, clones, replay, j):
    """Evaluate three counterfactual scopes on the SAME current and old probes."""
    sl = slice(start, start + 16)
    local = views[i].part(sl)
    y = None if labels is None else labels[i][sl]
    before = counts(local, u, j, y)
    after = counts(local, v, j, y)
    old = changed = 0
    free = []
    for key, idx in replay:
        if key in clones:
            index = slice(start + idx, start + idx + 1)
            score = counts(
                views[key].part(index),
                clones[key],
                j,
                None if labels is None else labels[key][index],
            )
            old += score
            changed += score
        else:
            free.append((key, idx))
    if free:
        bank, truth = batch(free, views, labels, start)
        old += counts(bank, u, j, truth)
        changed += counts(bank, v, j, truth)
    return Report(before, after, old, changed)


@dataclass
class Record:
    before: np.ndarray
    candidate: np.ndarray
    suggestion: int
    action: int
    probe: Report
    audit: Report

    def row(self):
        return [
            self.suggestion,
            self.action,
            *vars(self.probe).values(),
            *vars(self.audit).values(),
        ]


@dataclass
class History:
    final: np.ndarray
    clones: dict
    records: list

    def after(self, t):
        return self.final if t == len(self.records) else self.records[t].before


def play(policy, views, labels, stream, replays, j, limit, voter, fold, seed):
    if policy not in TRAJECTORIES or len(stream) != len(set(stream)) or not stream:
        raise ValueError("Unknown policy or invalid task order")
    if (policy == "blind") != (labels is None):
        raise ValueError("Only the blind stream must receive no labels")
    if len(replays) != len(stream) or j not in (0, 1):
        raise ValueError("Invalid interventions")
    if set(views) != set(stream) or any(v.score.shape != (2, 48) for v in views.values()):
        raise ValueError("Expected only practice questions for the encountered tasks")
    if labels is not None and (
        set(labels) != set(stream) or any(y.shape != (48,) for y in labels.values())
    ):
        raise ValueError("Expected only practice labels")
    grader = None if policy in ("agreement", "blind") else labels
    u = np.zeros(views[stream[0]].x.shape[-1], dtype=np.float64)
    state = History(u, {}, [])
    for t, i in enumerate(stream):
        own = views[i].part(slice(0, 16))
        y = proxy(own, u) if labels is None else labels[i][:16]
        v = propose(own, y, u, j, limit)
        probe = check(i, 16, views, grader, u, v, state.clones, replays[t], j)
        if policy in MODEL_VOTES:
            state_for_vote = np.zeros_like(u) if policy == "frozen_checked" else u
            suggestion = voter.choose(state_for_vote, probe.scores())
        elif policy.startswith("rule"):
            suggestion = int(np.argmax(probe.scores()))
        elif policy == "random_checked":
            suggestion = random_action(fold, seed, t)
        elif policy.startswith("share"):
            suggestion = SHARE
        else:
            suggestion = FORK
        if suggestion not in (KEEP, SHARE, FORK):
            raise ValueError("Invalid action")
        # For unchecked paths the audit is logged for comparison only.
        audit = check(i, 32, views, grader, u, v, state.clones, replays[t], j)
        if policy in ("model", "rule", "share", "fork"):
            action = suggestion
        else:
            action = audit.accept(suggestion)
        if policy == "student":
            voter.learn(audit.scores())
        state.records.append(Record(u, v, suggestion, action, probe, audit))
        if action == SHARE:
            u = v
        elif action == FORK:
            state.clones[i] = v
        state.final = u
    return state
