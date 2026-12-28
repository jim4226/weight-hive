"""Check second-family isolation with synthetic arrays and no model download."""

import unittest

import numpy as np

from prospect import capture, replica, second, tasks


class ReplicaCaptureTests(unittest.TestCase):
    def test_distinct_cache(self):
        self.assertNotEqual(second.name(0), capture.name(0))
        self.assertNotEqual(second.identifier(0), capture.identifier(0))
        self.assertNotEqual(second.identifier(0), second.identifier(1))
        self.assertEqual(second.BATCH, 12)

    def test_only_the_recorded_representation_is_accepted(self):
        n = sum(tasks.SIZE)
        row = dict(
            z=np.zeros((2, n, replica.INTERMEDIATE), np.float32),
            r=np.zeros((2, n, replica.HIDDEN), np.float32),
            d=np.ones(replica.HIDDEN, np.float64),
            eps=np.asarray(replica.EPS),
            device=np.asarray("cpu"),
            batch=np.asarray(second.BATCH),
            source=np.asarray("synthetic"),
        )
        self.assertIs(second.checked(row, "synthetic"), row)
        for key, wrong in (
            ("z", row["z"][:1]),
            ("r", row["r"][:, :-1]),
            ("d", np.zeros_like(row["d"])),
            ("d", np.full_like(row["d"], np.nan)),
            ("d", row["d"].astype(np.float32)),
            ("source", np.asarray("wrong")),
            ("device", np.asarray("other")),
            ("batch", np.asarray(11)),
            ("eps", np.asarray(1e-6)),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                second.checked({**row, key: wrong}, "synthetic")
