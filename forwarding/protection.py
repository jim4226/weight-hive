"""Keep an old linear readout fixed when applying a new final-layer weight patch."""

from dataclasses import dataclass

import numpy as np

from scope.edits import finite_2d


@dataclass(frozen=True)
class Constraint:
    fresh: np.ndarray
    old: np.ndarray
    solver: np.ndarray
    protected_rank: int

    @classmethod
    def build(cls, fresh, old):
        fresh, old = finite_2d(fresh), finite_2d(old)
        if fresh.shape[0] != old.shape[0]:
            raise ValueError("Different residual widths")
        u, s, _ = np.linalg.svd(old, full_matrices=False)
        rank = int((s > 1e-10 * s[0]).sum())
        kept = u[:, :rank]
        remaining = fresh - kept @ (kept.T @ fresh)
        # Relative tolerance alone would retain an entirely cancelled direction.
        v, d, vt = np.linalg.svd(remaining, full_matrices=False)
        valid = d > 1e-10 * np.linalg.norm(fresh, ord=2)
        solve = (v[:, valid] / d[valid]) @ vt[valid, :]
        return cls(fresh, old, solve, rank)

    def preserve(self, delta):
        delta = finite_2d(delta)
        if len(delta) != len(self.fresh):
            raise ValueError("Wrong layer width")
        target = self.fresh.T @ delta
        final = self.solver @ target
        if not (
            np.allclose(self.fresh.T @ final, target, rtol=1e-8, atol=1e-9)
            and np.allclose(self.old.T @ final, 0, atol=1e-9)
        ):
            raise ValueError("Conflicting objectives. Keep this edit local.")
        return final
