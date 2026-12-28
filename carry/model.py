"""Fit a score correction on other specialists. Never fit on the reply being predicted."""

from dataclasses import dataclass
import numpy as np

from handoff.policy import softmax

PENALTY = 0.03


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def features(shared):
    return np.concatenate([center(shared), softmax(shared)], axis=-1)


def retention(residual, keys):
    """Least-squares shrinkage for the next residual from the same specialist.

    Pair distinct requests within a training key. Average over ordered pairs.
    The inner products over distinct pairs equal the squared norm of the sum
    minus the sum of squared norms. This avoids a quadratic training array.
    """
    _, groups, counts = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), residual.shape[1]))
    np.add.at(sums, groups, residual)
    square = np.einsum("ij,ij->i", residual, residual)
    denom = square @ (counts[groups] - 1)
    if denom <= 1e-16:
        return 0.0
    return float(np.clip(((sums * sums).sum() - square.sum()) / denom, 0, 1))


@dataclass
class Map:
    weights: np.ndarray
    bias: np.ndarray
    rho: float
    width: float

    def predict(self, shared):
        return features(shared) @ self.weights + self.bias


def fit(shared, advice, group):
    """Train on aligned logit pairs. Neither a label nor a target key is an input."""
    z, s = (np.asarray(a, dtype=np.float64) for a in (shared, advice))
    if z.ndim != 2 or s.shape != z.shape or min(z.shape) < 2:
        raise ValueError("Need paired rows with matching dimensions")
    if not (np.isfinite(z).all() and np.isfinite(s).all()) or np.shape(group) != (len(z),):
        raise ValueError("Non-finite scores or wrong keys")
    x = features(z)
    mu = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    x = (x - mu) / scale
    y = center(s - z)
    avg = y.mean(axis=0)
    coeff = np.linalg.solve(x.T @ x + len(x) * PENALTY * np.eye(x.shape[1]), x.T @ (y - avg))
    resid = y - (x @ coeff + avg)
    w = coeff / scale[:, None]
    return Map(w, avg - mu @ w, retention(resid, group), float(np.median(np.ptp(resid, axis=1))))


def cross_fit(shared, advice, keys, n_keys):
    """Each specialist receives a map fitted exclusively on the other keys."""
    if set(np.unique(keys)) != set(range(n_keys)):
        raise ValueError("Each offered key needs a training fold")
    out = []
    for excluded in range(n_keys):
        ok = keys != excluded
        out.append(fit(shared[ok], advice[ok], keys[ok]))
    return out


def reuse_fraction(rho, counts):
    """Weight on the average observed correction after k calls."""
    return counts * rho / np.maximum(1 + (counts - 1) * rho, 1e-12)


def close_race(local, share, proxy, width):
    """Would a score error up to the typical range leave room to flip the winner?

    An error range no larger than w multiplies each class's odds by at most
    exp(w). A median training range is only an estimate of w at inference.
    """
    factor = np.exp(-np.minimum(width[:, None], 700))
    lo = proxy * factor / (1 - proxy + proxy * factor)
    hi = proxy / (proxy + (1 - proxy) * factor)
    top = (local + share[:, None] * proxy).argmax(1)
    ix = np.arange(len(top))
    possible = local + share[:, None] * hi
    possible[ix, top] = -np.inf
    floor = local[ix, top] + share * lo[ix, top]
    return floor <= possible.max(axis=1)
