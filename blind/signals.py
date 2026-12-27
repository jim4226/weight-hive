"""One enrolled history and one anonymous prefix. No article identifiers or targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COLUMNS = ("lexical", "activation", "coverage", "bigram", "peak")
HISTORY, PREFIX = 256, 32


@dataclass(frozen=True)
class Summary:
    tokens: np.ndarray
    weights: np.ndarray
    bigrams: np.ndarray
    centroids: np.ndarray


def _unit(x):
    """Normalize the last axis without squaring large inputs. Zero stays zero."""
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    with np.errstate(under="ignore"):
        result = np.divide(x, scale, out=np.zeros_like(x), where=scale != 0)
        length = np.sqrt((result * result).sum(axis=-1, keepdims=True))
        return np.divide(result, length, out=result, where=length != 0)


def _inputs(ids, hidden, length):
    ids, hidden = np.asarray(ids), np.asarray(hidden)
    if (
        ids.shape != (length,)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or int(ids.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError(f"Expected {length} nonnegative integer token IDs")
    if (
        hidden.ndim != 2
        or hidden.shape[0] != length
        or not hidden.shape[1]
        or hidden.dtype.kind not in "fiu"
    ):
        raise ValueError(f"Expected {length} rows of residual vectors")
    x = hidden.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite residuals")
    return ids.astype(np.int64, copy=False), _unit(x)


def prepare(ids, hidden) -> Summary:
    """Summarize two completed 128-token blocks using their short-context residuals."""
    ids, x = _inputs(ids, hidden, HISTORY)
    tokens, counts = np.unique(ids, return_counts=True)
    weights = _unit(counts.astype(np.float64))
    blocks = ids.reshape(2, 128)
    pairs = np.column_stack((blocks[:, :-1].ravel(), blocks[:, 1:].ravel()))
    bigrams = np.unique(pairs, axis=0)
    chunks = x.reshape(HISTORY // PREFIX, PREFIX, -1).mean(axis=1)
    centroids = _unit(np.vstack([x.mean(axis=0), chunks]))
    arrays = [a.copy(order="C") for a in (tokens, weights, bigrams, centroids)]
    for a in arrays:
        a.flags.writeable = False
    return Summary(*arrays)


def extract(summary: Summary, ids, hidden) -> np.ndarray:
    """Return COLUMNS in order, using exactly the first 32 tokens of one query."""
    ids, x = _inputs(ids, hidden, PREFIX)
    if not isinstance(summary, Summary) or x.shape[1] != summary.centroids.shape[1]:
        raise ValueError("Incompatible enrollment summary or residual width")
    tokens, counts = np.unique(ids, return_counts=True)
    common, past, now = np.intersect1d(
        summary.tokens, tokens, assume_unique=True, return_indices=True
    )
    query = _unit(counts.astype(np.float64))
    lexical = np.clip(summary.weights[past] @ query[now], 0.0, 1.0)
    coverage = len(common) / len(tokens)
    # Match ordered pairs directly. Sparse or large token IDs need no dense dictionary.
    left, right = summary.bigrams.T
    hits = (ids[:-1, None] == left) & (ids[1:, None] == right)
    bigram = hits.any(axis=1).mean()
    pooled = _unit(x.mean(axis=0))
    sims = np.clip(np.einsum("ij,j->i", summary.centroids, pooled), -1.0, 1.0)
    return np.array([lexical, sims[0], coverage, bigram, sims[1:].max()], dtype=np.float64)


def state_bytes(summary: Summary) -> int:
    """Logical bytes for the persistent arrays, excluding scratch and Python overhead."""
    return sum(
        x.nbytes for x in (summary.tokens, summary.weights, summary.bigrams, summary.centroids)
    )
