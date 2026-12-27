"""Vary only the feedback rows used for fitting each reader's personal corrections."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import model, outcomes
from .certify import always

CAPS = (4, 16, 64, 256)
METHODS = ("table", "all", "enabled")
PAIRS = (
    ("table", "blind"),
    ("enabled", "blind"),
    ("enabled", "table"),
    ("all", "blind"),
    ("all", "table"),
)


def _order(ratings, n):
    """Group by reader and sort each reader's assignments by the original comment index."""
    row, reader = ratings.row, ratings.reader
    if (
        not len(row)
        or row.shape != reader.shape
        or row.shape != ratings.y.shape
        or row.min() < 0
        or row.max() >= len(ratings.votes)
        or reader.min() < 0
        or reader.max() >= n
        or ratings.y.min() < 0
        or ratings.y.max() >= ratings.votes.shape[1]
    ):
        raise ValueError("Invalid reader assignments")
    counts = np.bincount(reader, minlength=n)
    if (counts == 0).any():
        raise ValueError("Missing reader history")
    order = np.lexsort((row, reader))
    if np.any((np.diff(reader[order]) == 0) & (np.diff(row[order]) == 0)):
        raise ValueError("Repeated reader on a comment")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
    return rank, counts


def _prefix(ratings, rank, cap):
    keep = rank < cap
    rows, y = ratings.row[keep], ratings.y[keep]
    counts = np.zeros_like(ratings.votes)
    np.add.at(counts, (rows, y), 1)
    return model.Ratings(rows, ratings.reader[keep], y, counts)


def _metric(report, n):
    correct, loss = report["correct"], report["loss"]
    if not 0 <= correct <= n or not np.isfinite(loss):
        raise ValueError("Invalid evaluation summary")
    return {"correct": correct, "percentage": 100 * correct / n, "loss": loss}


def learn(feedback_logits, ratings, validation_logits, target, n_readers, chosen_summary):
    """Fit four capped histories with the full policy's two selected penalties."""
    for logits, data in ((feedback_logits, ratings), (validation_logits, target)):
        if logits.shape != data.votes.shape or not np.isfinite(logits).all():
            raise ValueError("Expected finite logits per comment")
    rank, sizes = _order(ratings, n_readers)
    _order(target, n_readers)
    table = chosen_summary["bias"]["selected"]
    matrix = chosen_summary["matrix"]["selected"]
    n = len(target)
    validation = validation_logits[target.row]
    blind = _metric(model.report(validation, target.y), n)
    prefixes = {}

    def record(key, used, enabled, reports):
        methods = {name: _metric(reports[name], n) for name in METHODS}
        hits = {"blind": blind["correct"], **{name: v["correct"] for name, v in methods.items()}}
        prefixes[key] = {
            "feedback_rows": used,
            "enabled_readers": enabled,
            "methods": methods,
            "comparisons": {
                a + "_minus_" + b: {"change": (hits[a] - hits[b]) / n} for a, b in PAIRS
            },
        }

    fitted = []
    for cap in CAPS:
        data = _prefix(ratings, rank, cap)
        if len(data) != np.minimum(sizes, cap).sum():
            raise ValueError("Incorrect history length")
        x = feedback_logits[data.row]
        bias = model.personal(x, data, table["penalty"], n_readers, bias=True)
        bank = model.personal(x + bias[data.reader], data, matrix["penalty"], n_readers, bias=False)
        a = validation + bias[target.reader]
        updated = always(a, target.reader, bank)
        enabled = np.zeros(n_readers, dtype=bool)
        for g in range(n_readers):
            here = target.reader == g
            enabled[g] = model.authorize(
                model.report(a[here], target.y[here]),
                model.report(updated[here], target.y[here]),
                int(here.sum()),
            )
        full = np.where(enabled[target.reader, None], updated, a)
        reports = {
            "table": model.report(a, target.y),
            "all": model.report(updated, target.y),
            "enabled": model.report(full, target.y),
        }
        record(str(cap), len(data), int(enabled.sum()), reports)
        fitted.append({"bias": bias, "bank": bank, "enabled": enabled})
    record(
        "full",
        len(ratings),
        chosen_summary["enabled"],
        {"table": table, "all": matrix, "enabled": chosen_summary["validation"]},
    )
    arrays = {k: np.stack([state[k] for state in fitted]) for k in fitted[0]}
    return arrays, {
        "rows": n,
        "bias_penalty": table["penalty"],
        "matrix_penalty": matrix["penalty"],
        "blind": blind,
        "prefixes": prefixes,
    }


def score(scores, target, state, *, draws=outcomes.DRAWS):
    """Replay frozen caps. Use the original main predictions for the full-history endpoint."""
    n, comments = len(target), len(target.votes)
    sizes = np.bincount(target.row, minlength=comments)
    blind = scores["blind"]
    if blind.shape != (n, target.votes.shape[1]) or len(sizes) != comments or (sizes < 2).any():
        raise ValueError("Expected one score per judgment and all comments represented")
    readers, k = int(target.reader.max()) + 1, blind.shape[1]
    shape = (len(CAPS), readers)
    if (
        state["bias"].shape != shape + (k,)
        or state["bank"].shape != shape + (k, k)
        or state["enabled"].shape != shape
        or state["enabled"].dtype.kind != "b"
        or target.reader.min() < 0
    ):
        raise ValueError("Invalid frozen history shapes")
    base = _metric(model.report(blind, target.y), n)
    deltas, comparisons, prefixes = [], [], {}
    for i, key in enumerate((*map(str, CAPS), "full")):
        if key == "full":
            pred = scores
        else:
            policy = {k: state[k][i] for k in ("bias", "bank", "enabled")}
            pred = model.all_scores(blind, target.reader, policy)
        methods = {}
        ok = {"blind": blind.argmax(1) == target.y}
        for name in METHODS:
            if pred[name].shape != blind.shape:
                raise ValueError("Misaligned history predictions")
            methods[name] = _metric(model.report(pred[name], target.y), n)
            ok[name] = pred[name].argmax(1) == target.y
        pairs = {}
        for a, b in PAIRS:
            diff = ok[a].astype(int) - ok[b]
            by_comment = outcomes.count_by(diff, target.row, comments)
            hist = Counter(zip(sizes.tolist(), by_comment.tolist(), strict=True))
            row = {
                "fixed": int((diff == 1).sum()),
                "broken": int((diff == -1).sum()),
                "change": float(diff.mean()),
                "groups": [[s, d, freq] for (s, d), freq in sorted(hist.items())],
            }
            pairs[a + "_minus_" + b] = row
            comparisons.append(row)
            deltas.append(by_comment)
        prefixes[key] = {"methods": methods, "comparisons": pairs}
    intervals = outcomes.clustered(np.column_stack(deltas), sizes, draws=draws)
    for pair, (low, high) in zip(comparisons, intervals.T, strict=True):
        pair.update(low=float(low), high=float(high))
    return {
        "rows": n,
        "comments": comments,
        "seed": outcomes.SEED,
        "draws": draws,
        "blind": base,
        "prefixes": prefixes,
    }
