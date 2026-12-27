"""Keep only the fixed rank-one change required after an edit is accepted."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from direct.core import N, require_finite


@dataclass(frozen=True)
class Packed:
    axis: np.ndarray
    row: np.ndarray
    coordinates: np.ndarray

    @classmethod
    def pack(cls, basis, c, axis=None):
        c = np.asarray(c)
        require_finite(basis.axis, basis.directions, c)
        if c.shape != (N,) or not np.isin(c, (-2, -1, 0, 1, 2)).all():
            raise ValueError("Unexpected final edit")
        if axis is None:
            axis = basis.axis.copy()
        elif not np.array_equal(axis, basis.axis):
            raise ValueError("Cannot share a different output direction")
        coords = c.astype(np.int8)
        row = coords @ basis.directions
        require_finite(row)
        for a in (coords, axis, row):
            a.setflags(write=False)
        return cls(axis, row, coords)

    def matrix(self, c):
        if not np.array_equal(c, self.coordinates):
            raise ValueError("A compact tool only supports its accepted edit")
        return np.outer(self.axis, self.row).astype(np.float32)

    @property
    def private_bytes(self):
        """Numerical arrays plus one fixed float64 threshold, excluding shared axis."""
        return self.coordinates.nbytes + self.row.nbytes + 8
