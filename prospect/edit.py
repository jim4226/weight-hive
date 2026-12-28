"""One reversible direction in the actual final MLP. No classifier is added."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def axis(d):
    """Change the (B - A) numerator by one for a unit step."""
    d = np.asarray(d, dtype=np.float64)
    n = d @ d
    if d.ndim != 1 or not np.isfinite(n) or n <= 0:
        raise ValueError("Need a finite nonzero answer direction")
    return d / n


@dataclass(frozen=True)
class Views:
    """Answer orders × examples, with the *original* RMS as fixed feature scale."""

    x: np.ndarray
    score: np.ndarray

    def part(self, sl):
        return Views(self.x[:, sl], self.score[:, sl])

    def margin(self, u, j):
        # Only the sign is used for prediction. The post-edit RMS is strictly positive.
        return self.score[j] + self.x[j] @ u

    def response(self, u, j):
        return (self.margin(u, j) > 0).astype("uint8") ^ j

    def consistency(self, u):
        return self.response(u, 0) == self.response(u, 1)


def convert(data):
    z, r = (np.asarray(data[k], dtype=np.float64) for k in ("z", "r"))
    scale = np.sqrt(np.mean(r**2, -1) + float(data["eps"]))
    x = z / scale[..., None]
    m = r @ data["d"] / scale
    if not np.isfinite(m).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    return Views(x, m)


def propose(view, y, u, j, limit, reg=0.01):
    """Ridge regression to ±2 on this support, relative to the current parent.

    The projected Frobenius budget applies to the entire change since initialization.
    """
    x = view.x[j]
    y = np.asarray(y)
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all() or limit <= 0 or reg <= 0:
        raise ValueError("Invalid fitting problem")
    gram = x @ x.T
    lam = reg * np.trace(gram) / len(x)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("Degenerate features")
    residual = 4.0 * (y.astype(int) ^ j) - 2 - view.margin(u, j)
    delta = x.T @ np.linalg.solve(gram + lam * np.eye(len(x)), residual)
    v = u + delta
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm):
        raise ValueError("Nonfinite proposal")
    return v * (limit / norm) if norm > limit else v


def digit_logits(z, r, a, u, readout, eps):
    """Exact pre-softmax logits for three tokens after adding a u^T.

    Unlike A/B comparisons, centered controller votes compare scores across prompts.
    Their *post-edit* RMS scales must therefore be recomputed.
    """
    hidden = r + (z @ u)[..., None] * a
    rms = np.sqrt(np.mean(hidden**2, axis=-1, keepdims=True) + eps)
    return (hidden @ readout.T) / rms
