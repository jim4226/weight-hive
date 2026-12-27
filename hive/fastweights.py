"""Reversible weight edits to a transformer's final MLP. NumPy, no optimizer state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Features:
    """Rows from the final token. z enters down_proj, residual enters the final norm."""

    z: np.ndarray
    residual: np.ndarray

    def select(self, idx) -> Features:
        return Features(self.z[idx], self.residual[idx])


@dataclass(frozen=True)
class Delta:
    """The effective down_proj weight is W + left @ right, independent of storage."""

    left: np.ndarray   # [hidden, rank]
    right: np.ndarray  # [rank, intermediate]

    @property
    def size(self) -> int:
        return self.left.nbytes + self.right.nbytes

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return (z @ self.right.T) @ self.left.T

    def truncate(self, rank: int) -> Delta:
        """Top singular directions of the actual matrix, without materializing it."""
        if rank < 1:
            raise ValueError("rank must be positive")
        q, r = np.linalg.qr(self.left.astype(np.float64))
        u, s, vt = np.linalg.svd(r @ self.right, full_matrices=False)
        return Delta((q @ u[:, :rank]).astype(np.float32),
                     (s[:rank, None] * vt[:rank]).astype(np.float32))


@dataclass(frozen=True)
class Decoder:
    """The model's original answer rows, with its final RMSNorm scale folded in."""

    basis: np.ndarray
    eps: float

    def rms(self, residual):
        return np.sqrt(np.mean(np.square(residual), axis=1, keepdims=True) + self.eps)

    def logits(self, residual):
        return (residual / self.rms(residual)) @ self.basis.T

    def write(self, data: Features, labels: np.ndarray, first: int, width: int,
              penalty: float = 0.02, margin: float = 6.0) -> Delta:
        """Solve a ridge update using only the supplied labels and hidden states.

        Find the minimum-norm change to the pre-normalization residual that
        corrects the intended answer coordinates. Fit a linear map from the
        MLP activations to that change. RMS after the edit rescales all answer
        logits by the same positive number, so it preserves their ordering.
        """
        if not len(labels) or penalty <= 0 or width < 1 or first < 0:
            raise ValueError("empty support set or invalid solver parameters")
        if labels.shape != (len(data.z),) or len(labels) != len(data.residual):
            raise ValueError("support rows and labels must align")
        if first + width > len(self.basis) or not ((labels >= first) & (labels < first+width)).all():
            raise ValueError("support label outside the selected output columns")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("need integer labels")
        z = data.z.astype(np.float64)
        raw = data.residual.astype(np.float64)
        gram = z @ z.T
        scale = gram.trace() / len(z)
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(raw).all():
            raise ValueError("invalid activations")
        # Only the factored direction on these columns may vary. The frozen
        # output matrix is never edited or untied from the token embeddings.
        cols = slice(first, first+width)
        basis = self.basis.astype(np.float64)
        left = np.linalg.pinv(basis)[:, cols]
        scores = raw @ basis.T
        onehot = np.eye(width)[labels-first]
        target = scores.mean(axis=1, keepdims=True) + margin * self.rms(raw) * (onehot - 1 / width)
        gram.flat[::len(z)+1] += penalty * scale
        right = np.linalg.solve(gram, target - scores[:, cols]).T @ z
        return Delta(left.astype(np.float32), right.astype(np.float32))


def vote(views: np.ndarray) -> np.ndarray:
    """Average categorical distributions in the original label ordering."""
    if views.ndim != 3 or not np.isfinite(views).all():
        raise ValueError("expected finite [views, requests, labels] logits")
    ex = np.exp(views - views.max(axis=-1, keepdims=True))
    return (ex / ex.sum(axis=-1, keepdims=True)).mean(axis=0).argmax(axis=-1)


def keep_guesses(guesses: np.ndarray, allowed: int, positive: np.ndarray | None = None):
    """Filter a candidate stream. The one-bit arm never receives the correct class."""
    keep = (guesses >= 0) & (guesses < allowed)
    if positive is not None:
        if positive.shape != guesses.shape or positive.dtype != np.bool_:
            raise ValueError("one boolean per proposal required")
        keep &= positive
    return keep


def spawn(decoder: Decoder, support: Features, labels: np.ndarray, names: tuple[str, ...],
          width: int = 4, minimum: int = 8) -> dict[str, Delta]:
    """Register only sufficiently populated tools, no query or test supervision."""
    tools = {}
    for group, name in enumerate(names):
        selected = labels // width == group
        y = labels[selected]
        if len(y) >= minimum and len(np.unique(y)) >= 2:
            tools[name] = decoder.write(support.select(selected), y, group*width, width)
    return tools


def call(tools: Mapping[str, Delta], name: str, data: Features) -> np.ndarray:
    """A tool accepts only activations. Missing tools leave the residual unchanged."""
    if name not in tools:
        return data.residual.copy()
    return data.residual + tools[name](data.z)


def dispatch(decoder: Decoder, tools: Mapping[str, Delta], names: tuple[str, ...],
             data: Features, routes: np.ndarray) -> np.ndarray:
    """Invoke each requested specialist on its assigned rows. Never read true labels."""
    if routes.shape != (len(data.z),):
        raise ValueError("one route per request required")
    out = data.residual.copy()
    for i, name in enumerate(names):
        rows = np.flatnonzero(routes == i)
        if rows.size:
            out[rows] = call(tools, name, data.select(rows))
    return decoder.logits(out)


def merged_check(decoder: Decoder, data: Features, w: np.ndarray, delta: Delta) -> dict:
    """Cross-check low-rank application against a dense cloned projection."""
    proj = w.astype(np.float64)
    z = data.z.astype(np.float64)
    residual = data.residual.astype(np.float64)
    skip = residual - z @ proj.T
    edited = proj + delta.left.astype(np.float64) @ delta.right
    dense = decoder.logits(skip + z @ edited.T)
    compact = decoder.logits(data.residual + delta(data.z))
    err = np.abs(compact - dense)
    return {"max_logit_difference": float(err.max()),
            "choice_disagreements": int(np.sum(dense.argmax(1) != compact.argmax(1))),
            "rows": len(z)}
