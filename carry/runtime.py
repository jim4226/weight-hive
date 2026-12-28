"""Budgeted specialist requests using the expected correction from training."""

import numpy as np

from handoff.policy import check_logits, softmax
from .model import center, close_race, reuse_fraction


class Memory:
    """Independent short-lived biases. Use a new instance per batch of sessions.

    score() is called for active row indices only. From score() the expensive
    callback gets just the indices still requiring live advice. All scores
    refer to the same class order, with one row per session.
    """

    METHODS = ("live", "once", "prior", "unshrunk", "carry", "retry", "gate")

    def __init__(self, size, classes, mode):
        if (
            mode not in self.METHODS
            or type(size) is not int
            or type(classes) is not int
            or size <= 0
            or classes < 2
        ):
            raise ValueError("Invalid policy or shape")
        self.mode = mode
        self.average = np.zeros((size, classes))
        self.count = np.zeros(size, dtype=int)

    def score(self, rows, z, common, rho, width, fetch, *, local=None, share=None):
        """Return specialist or surrogate scores and the absolute row IDs contacted.

        z, common, rho and width are indexed by the active rows, in that order.
        For pure specialist forecasts omit local and share. When mixing, local
        contains the other heads' weighted probability mass and share contains
        the weight of the supplied specialist. No true labels are passed.
        """
        rows = np.asarray(rows)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or (rows < 0).any()
            or (rows >= len(self.count)).any()
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Expected unique active row indices")
        shape = (len(rows), self.average.shape[1])
        z = check_logits(z, shape)
        delta = check_logits(common, shape)
        rho = check_logits(rho, (len(rows),))
        width = check_logits(width, (len(rows),))
        if (rho < 0).any() or (rho > 1).any() or (width < 0).any():
            raise ValueError("Invalid shrinkage or width")
        n = self.count[rows]
        seen = n > 0
        model = self.mode
        if model == "once":
            delta = np.zeros_like(delta)
        fraction = seen if model in ("once", "unshrunk") else reuse_fraction(rho, n)
        pred = z + delta + fraction[:, None] * self.average[rows]
        ask = ~seen
        if model == "prior":
            ask[:] = False
        if model == "live":
            ask[:] = True
        if model in ("retry", "gate"):
            elig = seen & ((n < 4) if model == "retry" else True)
            if elig.any():
                if local is None and share is None:
                    local = np.zeros_like(z)
                    share = np.ones(len(z))
                local = check_logits(local, shape)
                share = check_logits(share, (len(rows),))
                if (
                    (share < 0).any()
                    or (share > 1).any()
                    or (local < 0).any()
                    or not np.allclose(local.sum(1) + share, 1)
                ):
                    raise ValueError("Invalid mixture")
                ask[elig] = close_race(local[elig], share[elig], softmax(pred[elig]), width[elig])
        requested = rows[ask]
        if len(requested):
            actual = check_logits(fetch(requested.copy()), (len(requested), shape[1]))
            residual = center(actual - z[ask]) - delta[ask]
            old = self.average[requested]
            updated = old + (residual - old) / (n[ask, None] + 1)
            if not np.isfinite(updated).all():
                raise ValueError("Non-finite update")
            self.average[requested] = updated
            self.count[requested] += 1
            pred[ask] = actual
        return pred, requested
