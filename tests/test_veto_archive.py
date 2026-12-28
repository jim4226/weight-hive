"""Check both kinds of differences in a streamed replay."""

from copy import deepcopy
import unittest

from tools import audit_streaming as audit


def fixture():
    return dict(
        scores={m: [0, 0.0] for m in audit.METHODS},
        branches={k: 0 for k in audit.BRANCHES},
        max_gain_error=0.0,
    )


class StreamArchive(unittest.TestCase):
    def test_counts_and_worst_error(self):
        a, b = fixture(), fixture()
        a["scores"]["write"] = [1, 0.0005]
        b["scores"]["write"] = [3, 0.0001]
        b["max_gain_error"] = 0.002
        a["branches"]["extra"] = 4
        report = audit.summarize([a, b])
        self.assertEqual(report["requests"], 8)
        self.assertEqual(report["targets"], 768)
        self.assertEqual(report["metrics"]["write"], dict(flips=4, max_error=0.0005))
        self.assertEqual(report["max_gain_error"], 0.002)
        self.assertEqual(report["decisions"]["extra"], 4)

    def test_reject_impossible_records(self):
        for key, value in (
            ("scores", [385, 0.0]),
            ("scores", [0, float("nan")]),
            ("scores", [True, 0.02]),
            ("branches", 5),
            ("branches", -1),
        ):
            row = deepcopy(fixture())
            row[key][next(iter(row[key]))] = value
            with self.assertRaises(ValueError):
                audit.summarize([row])
        with self.assertRaises(ValueError):
            audit.summarize([])

    def test_missing_route_and_extra_score(self):
        for key in ("scores", "branches"):
            x = fixture()
            x[key].pop(next(iter(x[key])))
            with self.assertRaises(ValueError):
                audit.batch(x)
            x = fixture()
            x[key]["unknown"] = 0
            with self.assertRaises(ValueError):
                audit.batch(x)
