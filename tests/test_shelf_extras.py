"""Online placement replay and exploratory matching checks."""

from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

from shelf import match, play

if __package__:
    from .test_shelf_archive import example
else:
    from test_shelf_archive import example


class Matching(TestCase):
    def test_count_and_alternatives(self):
        row = example()
        with patch.object(match, "DRAWS", 160):
            d = match.report([row, example("leave"), example("tools"), example("write")])
        all_groups = d["all"]
        self.assertEqual(all_groups["mixed"], 1)
        self.assertEqual(all_groups["writes"], 5)
        self.assertEqual(all_groups["calls"], 14)
        self.assertEqual(all_groups["applications"], 74)
        self.assertEqual(all_groups["match_counts"], {"4": 1, "1": 3})
        alt = d["alternatives"]
        self.assertEqual(alt["groups"], 1)
        actual = sum(t[1 | b][1] for t, b in zip(row["weights"], row["routed"]))
        expected = (
            sum(t[m | b][1] for m in (1, 2, 4, 8) for t, b in zip(row["weights"], row["routed"]))
            / 4
        )
        self.assertEqual(alt["chosen"]["correct"], actual)
        self.assertEqual(alt["matched"]["correct"], expected)
        self.assertEqual(alt["ci_pp"], [alt["pp"]] * 2)

    def test_absent_and_malformed(self):
        with patch.object(match, "DRAWS", 100):
            empty = match.report([example("tools")])["alternatives"]
        self.assertEqual(empty["groups"], 0)
        self.assertIsNone(empty["ci_nats"])
        x = example()
        x["decisions"]["chosen"][-1] = -1
        with self.assertRaises(ValueError):
            match.report([x])


class Playback(TestCase):
    def test_fixed_calls_and_manual(self):
        row = example()
        for fixed, write in (("tools", "none"), ("shared", "all"), ("chosen", "a")):
            self.assertEqual(play.replay(row, fixed), play.replay(row, "manual", write=write))
        self.assertEqual(play.replay(row, "shared")["calls"], 0)
        self.assertEqual(play.replay(row, "leave")["fixes"], 0)
        self.assertEqual(play.replay(row, "tools")["calls"], 8)
        self.assertEqual(play.replay(row, "manual", write="a, C")["calls"], 4)
        self.assertIn("Full-feedback", play.render(row, "online", request=3))

    def test_reject_invalid(self):
        for mode, arg in (
            ("oops", None),
            ("online", "A"),
            ("manual", ""),
            ("manual", "A,a"),
            ("manual", "E"),
        ):
            with self.assertRaises(ValueError):
                play.replay(example(), mode, write=arg)
        with self.assertRaises(ValueError):
            play.render(example(), request=13)

    def test_every_actual_request(self):
        archive = json.loads(play.SUMMARY.read_bytes())
        for mode in play.MODES:
            if mode == "manual":
                continue
            sessions = [play.replay(row, mode) for row in archive["rows"]]
            ref = archive["summary"]["methods"][mode]["all"]
            self.assertEqual(sum(x["calls"] for x in sessions), ref["calls"])
            self.assertEqual(sum(x["correct"] for x in sessions), ref["correct"])
            self.assertAlmostEqual(sum(x["nats"] for x in sessions) / 33, ref["nats"])
        with redirect_stdout(StringIO()) as out:
            play.main(["--group", "33", "--request", "12"])
        self.assertIn("Shelf 33", out.getvalue())
