"""Measure spillover from isolated banking edits into the frozen reader service.

The two edits act on the same final projection. Its input and the reader's
midpoint features stay fixed. The calculation uses captured activations
and float64 arithmetic throughout the reader readout.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hive.intent_data import digest
from perspective import capture, data, model, study

BANK_CLASSES = 14


def _shared(raw, state, installed):
    """Return the selected reader logits and the readout's residual block."""
    enc = model.Encoding.restore(state)
    x, z = enc.features(raw)
    head = state["initial"]
    scores = model.classify(x, head)
    if installed:
        scores += z @ state["patch"]
    # Only the first half of the two-block head sees a change. Its original
    # centering, intercept and midpoint already contributed to scores above.
    weight = head[: capture.WIDTH] / (np.sqrt(2) * enc.coords.scale[:, None])
    if not np.isfinite(weight).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite frozen reader scores")
    return scores, weight


def _edited(shared, weight, change):
    """Apply one residual change to the same selected baseline each time."""
    if not isinstance(change, (tuple, list)) or len(change) != 3:
        raise ValueError("Expected correction scores, directions and an invocation mask")
    scores, directions, invoked = map(np.asarray, change)
    n = len(shared)
    if (scores.shape != (n, BANK_CLASSES)
            or directions.shape != (capture.WIDTH, BANK_CLASSES)
            or invoked.shape != (n,) or invoked.dtype.kind != "b"):
        raise ValueError("Incompatible bank edit dimensions or invocation mask")
    for matrix in (scores, directions):
        if matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all():
            raise ValueError("Expected finite real bank factors")
    affected = np.any(scores != 0, axis=1)
    if invoked.any() and np.any(affected & ~invoked):
        raise ValueError("Bank correction supplied for an uncalled comment")
    scores, directions = (arr.astype(np.float64, copy=False) for arr in (scores, directions))
    out = shared.copy()
    # Limit temporary storage to a block of residuals. Always use the
    # original projection input, even when a reader update was installed.
    rows = np.flatnonzero(affected)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(rows), capture.SHARD):
            ix = rows[start : start + capture.SHARD]
            out[ix] += (scores[ix] @ directions.T) @ weight
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite reader scores after bank edit")
    return out, invoked, affected


def _winners(scores, target, personal):
    # Recompute the nonlinear personal correction from *these* scores.
    # Validation permissions and all historical parameters remain frozen.
    rows = scores[target.row]
    full = model.all_scores(rows, target.reader, personal)["enabled"]
    return dict(blind=rows.argmax(axis=1), enabled=full.argmax(axis=1))


def _compare(before, after, answer, affected):
    changed = before != after
    if np.any(changed & ~affected):
        raise ArithmeticError("Changed judgment on a comment with zero correction")
    was, now = before == answer, after == answer
    return dict(
        correct=int(now.sum()),
        changed=int(changed.sum()),
        fixed=int((now & ~was).sum()),
        broken=int((was & ~now).sum()),
    )


def evaluate(transform, *, lock=Path("results/reader/lock.json"),
             reference=Path("results/reader/summary.json"), cache=Path("cache/reader"),
             root=Path("cache/perspective")):
    """Give transform just the original float32 (residual, MLP input) pair.

    Each returned entry is (scores [N,14], directions [896,14], invoked [N]
    bool). An all-false mask denotes a shared write or no edit. Otherwise
    every skipped score row must be zero. A router making zero calls must
    zero all its rows before returning. Calls are counted per comment and
    changes per judgment, including changes caused by unmetered writes.
    """
    source = reference.read_bytes()
    summary = json.loads(source)
    frozen = digest(lock)
    if summary["lock"] != frozen:
        raise ValueError("Wrong reader selection record")
    labels, readers, parts = data.load(root)
    plan, state = study.validate_lock(lock, cache, parts)
    items = parts["test"]
    if digest(lock) != frozen or plan["dimensions"] != dict(classes=len(labels), readers=readers):
        raise ValueError("Reader selection changed")
    raw, signature = capture.read(cache, "test", items)
    if summary["features"] != signature:
        raise ValueError("Reader test features changed")
    capture.validate(raw, len(items))
    target = model.ratings(items, readers, len(labels))
    if (summary["comments"], summary["rows"], summary["readers"]) != (len(items), len(target), readers):
        raise ValueError("Reader test dimensions changed")
    shared, weight = _shared(raw, state, plan["installed"])
    personal = {k: state["main_" + k] for k in ("bias", "bank", "enabled")}
    baseline = _winners(shared, target, personal)
    hits = {k: int((v == target.y).sum()) for k, v in baseline.items()}
    for name, count in hits.items():
        recorded = summary["methods"][name]["correct"]
        if type(recorded) is not int or recorded != count:
            raise ValueError("Reader baseline changed for " + name)

    inputs = raw["x"].view(), raw["z"].view()
    for matrix in inputs:
        matrix.setflags(write=False)
    changes = transform(inputs)
    if not isinstance(changes, dict) or not changes:
        raise ValueError("Expected named banking edits")
    methods = {}
    for name, change in changes.items():
        if type(name) is not str or not name.strip():
            raise ValueError("Expected a method name")
        moved, invoked, affected = _edited(shared, weight, change)
        predictions = _winners(moved, target, personal)
        methods[name] = dict(calls=int(invoked.sum()), called_judgments=int(invoked[target.row].sum()))
        changed_rows = affected[target.row]
        for key, before in baseline.items():
            methods[name][key] = _compare(before, predictions[key], target.y, changed_rows)
    return dict(
        lock=frozen, reference=sha256(source).hexdigest(), features=signature,
        comments=len(items), judgments=len(target), baseline=hits, methods=methods,
    )
