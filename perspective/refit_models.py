"""Matched reader offsets plus either an indexed row or a soft mixture of rows."""

from __future__ import annotations

import numpy as np

from . import model


def hard_fit(a, data, penalty, readers):
    """Use one-hot winning classes in the same offset regression as the soft bank."""
    eye = np.eye(a.shape[1])
    x, y = eye[a.argmax(1)], eye[data.y]
    bank = []
    for g in range(readers):
        use = data.reader == g
        bank.append(model.logistic(x[use], y[use], penalty, a[use]))
    return np.stack(bank)


def lookup(a, reader, bank):
    return a + bank[reader, a.argmax(1)]


def extension(x, data, valid, target, bias, *, hard):
    """Hold offsets fixed. Tune the second stage and its permissions independently."""
    a = x[data.row] + bias[data.reader]
    t = valid[target.row] + bias[target.reader]
    n = len(bias)
    apply = lookup if hard else model.always

    def fit(penalty):
        if hard:
            return hard_fit(a, data, penalty, n)
        return model.personal(a, data, penalty, n, bias=False)

    bank, grid = model.select(
        model.TOOL_GRID,
        fit,
        lambda m: model.report(apply(t, target.reader, m), target.y),
        "hard lookup" if hard else "in-sample matrix",
    )
    full = apply(t, target.reader, bank)
    active = np.zeros(n, bool)
    for g in range(n):
        use = target.reader == g
        active[g] = model.authorize(
            model.report(t[use], target.y[use]),
            model.report(full[use], target.y[use]),
            int(use.sum()),
        )
    return bank, active, dict(matrix=grid, enabled=int(active.sum()))


def learn(oof, fitted, data, valid, target, original_bias):
    if (
        oof.shape != fitted.shape
        or oof.shape != data.votes.shape
        or valid.shape != target.votes.shape
    ):
        raise ValueError("Expected comment-level historical and validation logits")
    state, summary = model.personalize(
        oof, data, valid, target, len(original_bias), "refit", common=True
    )
    state["hard"], state["hard_enabled"], hard = extension(
        oof, data, valid, target, state["bias"], hard=True
    )
    state["direct"], state["direct_enabled"], direct = extension(
        fitted, data, valid, target, original_bias, hard=False
    )
    return state, dict(soft=summary, hard=hard, direct=direct)


def predict(blind, reader, state, original_bias, previous):
    """Prediction inputs contain rows and reader ordinals but no true labels."""
    scores = model.all_scores(blind, reader, state)
    table = scores["table"]
    hard = lookup(table, reader, state["hard"])
    original = blind + original_bias[reader]
    direct = model.always(original, reader, state["direct"])
    wrong = (reader + 1) % len(original_bias)
    scores.update(
        blind=blind,
        previous=previous,
        original=original,
        wrong_reader=model.all_scores(blind, wrong, state)["enabled"],
        hard_all=hard,
        hard=np.where(state["hard_enabled"][reader, None], hard, table),
        direct_all=direct,
        direct=np.where(state["direct_enabled"][reader, None], direct, original),
    )
    return scores
