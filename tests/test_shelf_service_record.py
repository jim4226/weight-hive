"""Challenge the published live trace, including restoration and source routing."""

from copy import deepcopy
from unittest import TestCase

from tools import audit_service as service


class Record(TestCase):
    @classmethod
    def setUpClass(cls):
        base = service.base
        cls.data = base.load(base.PATH / "summary.json", base.PIN)
        cls.live = base.load(base.PATH / "service.json", service.PIN)

    def test_replay_is_complete(self):
        report = service.check(self.live, self.data)
        self.assertEqual((report["writes"], report["calls"], report["targets"]), (63, 186, 38_016))
        self.assertEqual(
            report["correct"], self.data["summary"]["methods"]["chosen"]["all"]["correct"]
        )
        self.assertEqual(
            report["changed_masks"]
            + report["route_disagreements"]
            + report["winner_disagreements"],
            0,
        )

    def test_reject_bad_archive(self):
        for key, value in (
            ("calls", 12),
            ("nll_sum", 8000.0),
            ("correct", 0),
            ("restored", False),
            ("routes", [0] * 12),
            ("max_cosine_error", float("nan")),
        ):
            row = deepcopy(self.live)
            row["rows"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                service.check(row, self.data)
