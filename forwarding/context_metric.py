"""Score actual next tokens and forward KL for low-rank final-residual changes."""

from __future__ import annotations

import numpy as np

BATCH = 16


def _matrix(value):
    x = np.asarray(value)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty real matrix")
    x = np.asarray(x, dtype=np.float64)
    # Avoid a vocabulary-sized boolean copy for the finite check.
    for start in range(0, len(x), 4096):
        if not np.isfinite(x[start : start + 4096]).all():
            raise ValueError("Nonfinite matrix")
    return x


def _normalize(logits, residual, eps, truth, result, rows):
    """Turn a private logits buffer into log probabilities and record its predictions."""
    rms = np.sqrt(np.mean(residual * residual, axis=1, keepdims=True) + eps)
    logits /= rms
    result["top"][rows] = logits.argmax(axis=1)
    logits -= logits.max(axis=1, keepdims=True)
    # Only one vocabulary row of additional working memory is needed.
    sums = np.array([np.exp(row).sum() for row in logits])
    logits -= np.log(sums[:, None])
    result["loss"][rows] = -logits[np.arange(len(logits)), truth[rows]]


def _plans(changes, vocab, n, d):
    """Reuse V @ basis for all policies sharing the same basis object."""
    projections = {}
    plans = {}
    for tag, (scores, basis) in changes.items():
        if tag == "original":
            raise ValueError("The original policy name is reserved")
        identity = id(basis)
        scores, basis = _matrix(scores), _matrix(basis)
        if len(scores) != n or basis.shape != (d, scores.shape[1]):
            raise ValueError("Misaligned score or basis matrix")
        if identity not in projections:
            projections[identity] = np.matmul(vocab, basis)
        plans[tag] = (scores, basis, projections[identity])
    return plans


def evaluate(x, changes, vocab, eps, truth) -> dict:
    """Return per-row KL(original || policy), true-token loss in nats and dense top index.

    The vocabulary rows already include the final RMSNorm scale. For each edit
    (S, B), reuse X @ V.T and add S @ (V @ B).T. The RMS denominator must be
    recomputed from X + S @ B.T, including its cross term with the old residual.
    """
    x, vocab = _matrix(x), _matrix(vocab)
    n, d = x.shape
    truth = np.asarray(truth)
    if (
        vocab.shape[1] != d
        or truth.shape != (n,)
        or truth.dtype.kind not in "iu"
        or truth.min() < 0
        or truth.max() >= len(vocab)
        or np.asarray(eps).dtype.kind not in "fiu"
        or np.ndim(eps) != 0
        or not 0 < float(eps) < np.inf
    ):
        raise ValueError("Invalid vocabulary, true token index or RMS epsilon")
    eps = float(eps)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        plans = _plans(changes, vocab, n, d)
        results = {
            tag: {"kl": np.zeros(n), "loss": np.empty(n), "top": np.empty(n, dtype=np.int64)}
            for tag in ("original", *plans)
        }
        original = results["original"]
        # Fixed working set, independent of the number of examples or policies.
        buffers = np.empty((4, min(BATCH, n), len(vocab)))
        for start in range(0, n, BATCH):
            rows = slice(start, start + BATCH)
            raw = x[rows]
            base, logp, prob, logq = buffers[:, : len(raw)]
            np.matmul(raw, vocab.T, out=base)
            np.copyto(logp, base)
            _normalize(logp, raw, eps, truth, original, rows)
            np.exp(logp, out=prob)
            for tag, (scores, basis, projection) in plans.items():
                out = results[tag]
                b = scores[rows]
                moved = raw + b @ basis.T
                same = (moved == raw).all(axis=1)
                if same.all():
                    for key in ("top", "loss"):
                        out[key][rows] = original[key][rows]
                    continue
                np.matmul(b, projection.T, out=logq)
                logq += base
                # Respect exact identities even if factoring changes summation order.
                logq[(moved == 0).all(axis=1)] = 0
                if same.any():
                    np.copyto(logq, base, where=same[:, None])
                _normalize(logq, moved, eps, truth, out, rows)
                np.subtract(logp, logq, out=logq)
                kl = np.einsum("ij,ij->i", prob, logq)
                if not np.isfinite(kl).all() or kl.min() < -1e-10:
                    raise ArithmeticError("Invalid forward KL")
                out["kl"][rows] = np.maximum(kl, 0)
        return results
