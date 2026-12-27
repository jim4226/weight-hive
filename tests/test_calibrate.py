import unittest

import numpy as np

from hive.calibrate import Router, edited_predictions, restrict, train_tools
from hive.compare import Replay
from hive.fastweights import Decoder, Features
from hive.intent_data import menu


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.model = Decoder(np.eye(20), 1e-6)
        self.gamma = rng.uniform(.8, 1.1, 20)
        n = 64
        self.batch = Replay(Features(rng.normal(size=(n, 40)), rng.normal(size=(n, 20))),
                            rng.normal(size=(3, n, 20)), [str(i) for i in range(n)])
        self.ans = np.arange(n) % 20
        self.router = Router.from_support(self.model, self.gamma, self.batch,
                                          rng.normal(size=(20,20)), rng.normal(size=(120,20)))

    def test_frozen_statistics(self):
        self.assertTrue(np.allclose(self.router.prior, self.batch.views.mean(1,keepdims=True)))
        idx = [31, 2, 31]
        together = self.router.scores(self.model, self.gamma, self.batch)
        separate = self.router.scores(self.model, self.gamma, self.batch.select(idx))
        for k in together:
            np.testing.assert_allclose(together[k][idx], separate[k], atol=1e-9)
        self.assertTrue(np.isfinite(together["teacher"]).all())

    def test_routes(self):
        # Two globally strongest answers sit outside the requested group.
        s = np.zeros((2,20))
        s[:,19] = 100
        s[0,3], s[1,12] = 2., 5.
        np.testing.assert_array_equal(restrict(s, np.array([0,3])), [3,12])
        self.assertEqual(menu(7), [7,8,9,10,11,12,13,14,15,16,17,18,19,0,1,2,3,4,5,6])

    def test_budgets(self):
        for mode, fb in (("self", self.ans), ("confirmed", self.ans), ("labeled", None)):
            with self.assertRaises(ValueError):
                train_tools(self.model, self.batch, self.ans, mode, fb)
        ok = self.ans < 4
        bank, _, y, rows = train_tools(self.model, self.batch, self.ans, "confirmed", ok)
        np.testing.assert_array_equal(rows, np.flatnonzero(ok))
        np.testing.assert_array_equal(y, self.ans[ok])
        self.assertEqual(list(bank.tools), ["travel"])
        # Called on travel only. If a specialist wasn't built, use the caller.
        out, called = edited_predictions(self.model, bank, self.batch, self.ans)
        np.testing.assert_array_equal(called, ok)
        np.testing.assert_array_equal(out["hive"][~ok], self.ans[~ok])
        self.assertTrue((out["hive"][ok] < 4).all())
        for answer in out.values():
            np.testing.assert_array_equal(answer[self.ans >= 16], self.ans[self.ans >= 16])

    def test_missing_support(self):
        with self.assertRaisesRegex(ValueError, "empty support"):
            train_tools(self.model, self.batch, self.ans, "confirmed", self.ans < 0)
