"""Retrieval and abstention. No evaluation task identifiers or answer labels."""

from hashlib import blake2b

import numpy as np


def lexical(rows, bins=4096):
    """A content-only alternative without the repeated instruction or options."""
    out = np.zeros((len(rows), bins), dtype=np.float64)
    for r, body in enumerate(rows):
        x = "  " + " ".join(body.casefold().split()) + "  "
        for i in range(len(x) - 2):
            key = blake2b(x[i : i + 3].encode("utf8"), digest_size=2).digest()
            out[r, int.from_bytes(key, "big") % bins] += 1
    return out


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (np.isfinite(length).all() and (length > 0).all()):
        raise ValueError("Expected finite, nonzero vectors")
    return x / length


def centroid(x):
    """One unit vector per registered key. Leading axes can enumerate keys."""
    return unit(unit(x).mean(axis=-2))


def features(train, query, prototypes):
    """Each cosine uses only the given row and one independently fitted centroid."""
    return unit(train) @ prototypes.T, unit(query) @ prototypes.T


def threshold(correct, full, missing):
    """Maximize correct acceptance + unknown rejection with strict acceptance."""
    if (
        full.ndim != 1
        or not len(full)
        or correct.shape != full.shape
        or missing.shape != full.shape
        or correct.dtype != np.bool_
        or not np.isfinite(full).all()
        or not np.isfinite(missing).all()
        or (missing > full).any()
    ):
        raise ValueError("Bad calibration scores")
    # As a cutoff passes each score, gain rejections and lose correct calls.
    values, groups = np.unique(np.concatenate([missing, full]), return_inverse=True)
    changes = np.bincount(groups[: len(full)], minlength=len(values))
    changes -= np.bincount(groups[len(full) :][correct], minlength=len(values))
    curve = np.concatenate([[0], changes.cumsum()])
    i = len(curve) - 1 - curve[::-1].argmax()
    return -np.inf if i == 0 else float(values[i - 1])


def calibrate(rows):
    """Axes: registered source, calibration example, registered centroid."""
    if (
        rows.ndim != 3
        or rows.shape[0] != rows.shape[-1]
        or rows.shape[0] < 2
        or not rows.shape[1]
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected at least two calibration sources")
    m, n, _ = rows.shape
    a = np.asarray(rows, dtype=np.float64).reshape(m * n, m)
    own = np.arange(m).repeat(n)
    full = a.argmax(1)
    alt = a.copy()
    alt[np.arange(len(own)), own] = -np.inf
    return threshold(full == own, a.max(1), alt.max(1))


def route(bank, calibration, queries):
    """Return bank positions in the global table. Index n means abstain."""
    n = calibration.shape[0]
    keys = np.asarray(bank, dtype=int)
    if (
        keys.ndim != 1
        or len(set(keys)) != len(bank)
        or (keys < 0).any()
        or (keys >= n).any()
        or calibration.shape[-1] != n
        or queries.shape[-1] != n
    ):
        raise ValueError("Bad key inventory")
    cutoff = calibrate(calibration[keys][:, :, keys])
    available = queries[..., keys]
    if not np.isfinite(available).all():
        raise ValueError("Nonfinite query scores")
    selected = keys[available.argmax(axis=-1)]
    return selected, np.where(available.max(axis=-1) > cutoff, selected, n)
