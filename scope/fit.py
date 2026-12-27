"""Train-only selection and strong alternatives that see identical examples."""

from __future__ import annotations

import numpy as np

from .capture import load
from .data import N_LABELS, TRAIN
from .edits import Batch, Coordinates, Head, corrections
from .selection import (
    N_CONTEXTS,
    STRENGTHS,
    Decision,
    candidate_scores,
    dispatch,
    hit,
    select,
    targets,
)

WIDTH = 1024


def target_ids(rows):
    return np.array([e.label for e in rows], dtype=int)


def region_ids(rows):
    return np.array([e.region for e in rows], dtype=int)


def batch(rows, features, coords):
    return Batch(*coords.encode(*features), region_ids(rows), np.eye(N_LABELS)[target_ids(rows)])


def training(cache, parts):
    features = load(cache, "base", parts["base"])
    coords = Coordinates.fit(*features, WIDTH)
    groups = {"base": batch(parts["base"], features, coords)}
    for part in list(TRAIN)[1:]:
        groups[part] = batch(parts[part], load(cache, part, parts[part]), coords)
    return coords, groups


def task(batches, problem):
    if problem == "native":
        return dict(batches)
    if problem != "conflict":
        raise ValueError("Unknown experiment")
    maps = targets(batches["base"].y)
    return {
        name: b if name == "base" else Batch(b.x, b.z, b.group, dispatch(b.y, b.group, maps))
        for name, b in batches.items()
    }


def full_features(b, key):
    if key == "pooled":
        return b.x
    if key == "concat":
        return np.hstack([b.x, b.z]) / np.sqrt(2)
    raise ValueError("Unknown feature recipe")


def reference(train, x, key, reg):
    a = full_features(train, key)
    return Head.train(a, train.y, reg)(full_features(x, key))


def local_reference(train, x, reg):
    scores = np.zeros((len(x), train.y.shape[1]))
    for g in range(N_CONTEXTS):
        match = train.group == g
        on = x.group == g
        model = Head.train(train.x[match], train.y[match], reg)
        scores[on] = model(x.x[on])
    return scores


def neighborhood(train, x):
    """Cosine 1-NN with at most 256 by n similarity entries at a time."""

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    values = unit(train.x)
    out = []
    for i in range(0, len(x), 256):
        sim = unit(x.x[i : i + 256]) @ values.T
        out.extend(sim.argmax(axis=1).tolist())
    return train.y[out].argmax(axis=1)


def refs(training_rows, current, key, reg):
    if key.startswith("local"):
        return local_reference(training_rows, current, reg)
    return reference(training_rows, current, key.removesuffix("_recent"), reg)


def choose_references(groups):
    older, updates, sample, tune = (groups[k] for k in TRAIN)
    new = Batch.join(updates, sample)
    combined = Batch.join(older, new)
    settings = {}
    for key in ("pooled", "concat", "local", "pooled_recent", "local_recent"):
        prefix = new if key.endswith("_recent") else combined
        scores = [hit(refs(prefix, tune, key, reg), tune.y) for reg in STRENGTHS]
        settings[key] = dict(reg=STRENGTHS[int(np.argmax(scores))], correct=scores)
    return settings


def fit(groups):
    base, write, guard, tune = (groups[k] for k in TRAIN)
    reg = 0.05  # The initial head is identical under both tasks.
    head = Head.train(base.x, base.y, reg)
    choices, config, g, t = candidate_scores(head, write, guard, tune)
    rules, grid, best, picks = select(g, t, guard.y, tune.y, config["gains"])
    report = {}
    for key, rule in rules.items():
        scores, calls = rule.apply(t)
        report[key] = dict(correct=hit(scores, tune.y), calls=int(calls.sum()))
    return dict(
        head_penalty=reg,
        banks=choices,
        bank=config,
        policy_grid=grid,
        selected=best,
        picks=picks.tolist(),
        rules={key: rule.record() for key, rule in rules.items()},
        tune=report,
    )


def build(groups, plan):
    """Same head and gates, re-estimate all corrections using the training messages."""
    base = groups["base"]
    updates = Batch.join(*(groups[k] for k in ("write", "guard", "tune")))
    head = Head.train(base.x, base.y, plan["head_penalty"])
    config = plan["bank"]
    bank = corrections(head, updates, N_CONTEXTS, config["reg"], config["joint"])
    policies = {k: Decision.parse(v) for k, v in plan["rules"].items()}
    return head, bank, policies
