"""One-rank paired-display updates and immutable histories, with no exam interface."""

import numpy as np

from . import edit, stream
from .paired_plan import OFFERED


def norm_bound(v, limit):
    n = np.linalg.norm(v, axis=0, keepdims=True)
    if limit <= 0 or not np.isfinite(limit) or not np.isfinite(n).all():
        raise ValueError("Invalid norm")
    return v * (limit / np.maximum(limit, n))


def support(view):
    """Both displays for each of the 16 allowed inputs, then their fixed residual."""
    if view.score.shape != (2, 16) or view.x.shape[:2] != (2, 16):
        raise ValueError("The paired update receives only the 16 fitting examples")
    return view.x.reshape(32, -1), -np.tile(view.score.mean(0), 2)


def solve(x, direction, limit, center=None):
    """Same ridge penalty as the main fit. Shared solve for alternative targets."""
    if direction.shape[0] != x.shape[0] or not x.size:
        raise ValueError("Mismatched support")
    gram = x @ x.T
    lam = 0.01 * np.trace(gram) / len(x)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("Bad support")
    if center is not None:
        direction = direction - x @ center
    gram.flat[:: len(gram) + 1] += lam
    v = x.T @ np.linalg.solve(gram, direction)
    if center is not None:
        v += center
    return norm_bound(v, limit)


def target(view):
    return (view.score[0] > view.score[1]).astype("uint8")


def play(mode, views, order, replays, j, limit, voter):
    if mode not in OFFERED or set(views) != set(order) or len(set(order)) != len(order):
        raise ValueError("Unknown policy or stream")
    if len(replays) != len(order) or j not in (0, 1):
        raise ValueError("Bad schedule")
    if any(v.score.shape != (2, 48) for v in views.values()):
        raise ValueError("Only practice rows")
    u = np.zeros(views[order[0]].x.shape[-1], dtype=np.float64)
    h = stream.History(u, {}, [])
    teacher = {}
    for t, i in enumerate(order):
        if any(k not in teacher or not 0 <= idx < 16 for k, idx in replays[t]):
            raise ValueError("Out-of-scope replay")
        own = views[i]
        x, residual = support(own.part(slice(16)))
        v = solve(x, residual, limit, u)
        teacher[i] = np.zeros(48, dtype="uint8")
        teacher[i][16:32] = target(own.part(slice(16, 32)))
        probe = stream.check(i, 16, views, teacher, u, v, h.clones, replays[t], j)
        if mode == "distill":
            suggestion = voter.choose(u, probe.scores())
        elif mode == "arithmetic":
            suggestion = int(np.argmax(probe.scores()))
        else:
            suggestion = stream.SHARE if mode == "broadcast" else stream.FORK
        if suggestion not in (stream.KEEP, stream.SHARE, stream.FORK):
            raise ValueError("Malformed vote")
        teacher[i][32:] = target(own.part(slice(32, 48)))
        audit = stream.check(i, 32, views, teacher, u, v, h.clones, replays[t], j)
        action = suggestion if mode in ("broadcast", "isolate") else audit.accept(suggestion)
        h.records.append(stream.Record(u, v, suggestion, action, probe, audit))
        if action == stream.SHARE:
            u = v
        elif action == stream.FORK:
            h.clones[i] = v
        h.final = u
    return h


def reconstruct(kind, views, labels, order, j, limit, rows):
    """Replay the installed updates in the original study using its saved actions."""
    if kind not in ("checked", "blind", "student"):
        raise ValueError("Unknown trace")
    if (kind == "blind") != (labels is None):
        raise ValueError("Blind replay must not receive the reference labels")
    u = np.zeros(views[order[0]].x.shape[-1], dtype=np.float64)
    h = stream.History(u, {}, [])
    for i, row in zip(order, rows, strict=True):
        own = views[i].part(slice(16))
        y = stream.proxy(own, u) if labels is None else labels[i][:16]
        v = edit.propose(own, y, u, j, limit)
        suggestion, action, *counts = map(int, row)
        probe, audit = stream.Report(*counts[:4]), stream.Report(*counts[4:])
        if action != audit.accept(suggestion):
            raise ValueError("Reconstruction does not match veto")
        h.records.append(stream.Record(u, v, suggestion, action, probe, audit))
        if action == stream.SHARE:
            u = v
        elif action == stream.FORK:
            h.clones[i] = v
        h.final = u
    return h


def pooled(views, labels, order, stops, limit):
    """Both pooled arms share a linear system. Only the second RHS takes labels."""
    if set(order) != set(views) or set(order) != set(labels) or stops[-1] != len(order):
        raise ValueError("Invalid pool")
    p = views[order[0]].x.shape[-1]
    rows, offsets, answers, means = [], [], [], []
    fitted = [(np.zeros((p, 2)), 0.0)]
    for t, i in enumerate(order, 1):
        view = views[i]
        x, correction = support(view)
        y = np.asarray(labels[i], dtype=np.int64)
        if y.shape != (16,) or not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid practice label")
        supervised = 4 * y - 2
        rows.append(x)
        offsets.append(correction)
        answers.append(np.r_[supervised, -supervised] - view.score.ravel())
        means.append(view.score.mean())
        if t in stops:
            y0, y1 = np.concatenate(offsets), np.concatenate(answers)
            weights = solve(np.concatenate(rows), np.column_stack([y0, y1]), limit)
            fitted.append((weights, float(np.mean(means))))
    return fitted


def choices(margins):
    """Raw B-minus-A scores -> canonical prediction for each display."""
    return (margins > 0).astype("uint8") ^ np.array([[0], [1]], dtype="uint8")


def parts(before, after):
    """Replace the midpoint only, then the contrast only, relative to the start."""
    if before.shape != after.shape or before.ndim != 2 or before.shape[0] != 2:
        raise ValueError("Need paired margins")
    change = (after - before).mean(0)
    return np.stack([choices(before + change), choices(after - change)])
