"""Generate private comment-level historical scores for the reader refit comparison."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from hive.intent_data import digest
from . import capture, data, model, study

BASE = Path("cache/reader")
CACHE = Path("cache/refit_reader")
HISTORY = CACHE / "history.npz"
SOURCE = Path("results/reader")
LOCK = BASE / "lock.json"


def recipe():
    h = sha256(study.code().encode())
    for name in ("refit.md", "refit_fit.py"):
        h.update(Path(__file__).with_name(name).read_text(encoding="utf8").encode())
    return h.hexdigest()


def original(stages):
    """Check provenance on the previous run. Expose only the requested splits."""
    if digest(LOCK) != digest(SOURCE / "lock.json"):
        raise ValueError("Expected the archived refit")
    labels, n, parts = data.load()
    record, state = study.validate_lock(LOCK, BASE, parts)
    if record["dimensions"] != dict(classes=len(labels), readers=n):
        raise ValueError("Changed label or reader count")
    return record, state, {k: parts[k] for k in stages}


def features(name, items, encoder, signature):
    raw, actual = capture.read(BASE, name, items)
    if actual != signature:
        raise ValueError("Unexpected feature signature")
    x, z = encoder.features(raw)
    joint = np.column_stack([x, z])
    joint /= np.sqrt(2)
    return joint


def crossfit(x, votes, penalty, folds=model.FOLDS):
    """Each comment and all of its ratings stay out of its own head fit."""
    if not 2 <= folds <= len(x) or len(x) != len(votes):
        raise ValueError("Invalid folds or comments")
    groups = np.arange(len(x)) % folds
    scores = np.empty_like(votes, dtype=float)
    for i in range(folds):
        train = groups != i
        head = model.logistic(x[train], votes[train], penalty * float(train.mean()), intercept=True)
        scores[~train] = model.classify(x[~train], head)
        print("Historical fold", i + 1, "of", folds, flush=True)
    return scores


def read_history(shape):
    with np.load(HISTORY, allow_pickle=False) as f:
        if f["recipe"].item() != recipe() or f["lock"].item() != digest(LOCK):
            raise ValueError("Stale historical scores")
        oof, fitted = f["oof"], f["fitted"]
    if any(x.shape != shape or not np.isfinite(x).all() for x in (oof, fitted)):
        raise ValueError("Invalid historical scores")
    return oof, fitted


def prepare():
    if HISTORY.exists():
        raise FileExistsError(HISTORY)
    code, lock = recipe(), digest(LOCK)
    old, state, parts = original(("fit", "feedback"))
    enc = model.Encoding.restore(state)
    k, n = old["dimensions"]["classes"], old["dimensions"]["readers"]
    total = sum(len(items) for items in parts.values())
    x = np.empty((total, len(state["refit"]) - 1))
    votes = np.empty((total, k))
    start = 0
    for name, items in parts.items():
        use = slice(start, start + len(items))
        x[use] = features(name, items, enc, old["features"][name])
        votes[use] = model.ratings(items, n, k).votes
        start += len(items)
    print("Cross-fitting", len(x), "comments", int(votes.sum()), "judgments", flush=True)
    fitted = model.classify(x, state["refit"])
    oof = crossfit(x, votes, old["refit"]["selected"]["penalty"])
    if code != recipe() or lock != digest(LOCK):
        raise ValueError("Changed recipe or original run during fitting")
    atomic_npz(HISTORY, recipe=code, lock=lock, fitted=fitted, oof=oof)
    read_history(votes.shape)
    print("History digest", digest(HISTORY), flush=True)


if __name__ == "__main__":
    prepare()
