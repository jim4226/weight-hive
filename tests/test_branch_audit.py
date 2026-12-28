"""Exercise the independent verifier with a hand-constructed split decision."""

import unittest

from replaycheck import branch_audit as audit


def path(small, full, index):
    # At step three the current task improves and two unprotected tasks exist.
    old, new = (11, 11 + small)
    before, after = (19, 19 + full)
    veto = (small if index < 2 else full) < 0
    action = (2 if index in (1, 3) else 0) if veto else 1
    rows = [[0] * 10 + [-1, -1] for _ in range(30)]
    rows[2] = [1, action, 4, 6, 7, 8, 5, 7, old, new, before, after]
    return rows


class TestBranchAudit(unittest.TestCase):
    def test_policy_cost_and_exposure(self):
        for sample, census in [(-1, 2), (1, -1), (-1, -1), (0, 0)]:
            for i in range(4):
                rows = path(sample, census, i)
                info, counts = audit.validate(rows, i)
                saved = int(rows[2][1] == 2)
                self.assertEqual(counts["redirected"], saved)
                self.assertEqual(counts["old_rows"], 16 if i < 2 else 32)
                self.assertEqual(info[3][0], 3 - saved)
                self.assertEqual(counts["shares"], int(rows[2][1] == 1))

    def test_rejects_illegal_destinations_and_missing_evidence(self):
        for i in range(4):
            rows = path(-1, 1, i)
            for j, value in [(0, 6), (1, (rows[2][1] + 1) % 3),
                             (2, True), (3, 19), (7, 5), (10, -1), (11, 33)]:
                with self.subTest(arm=i, column=j):
                    sample = path(-1, 1, i)
                    sample[2][j] = value
                    with self.assertRaises(ValueError):
                        audit.validate(sample, i)
            with self.assertRaises(ValueError):
                audit.validate(rows[:-1], i)

    def test_protected_row_cannot_flip(self):
        rows = path(-1, 1, 0)
        rows[0] = [2, 2, 1, 5, 0, 0, 3, 5, 0, 0, -1, -1]
        rows[1][8] = 1
        with self.assertRaisesRegex(ValueError, "Protected answers changed"):
            audit.validate(rows, 0)


if __name__ == "__main__":
    unittest.main()
