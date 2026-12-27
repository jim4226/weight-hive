"""Integrity checks for the single-file report. No browser, network or models needed."""

from html.parser import HTMLParser
import json
from pathlib import Path
import unittest

from web import build


class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.targets = []
        self.external_resources = []
        self.data = []
        self.payload = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if a.get("href", "").startswith("#"):
            self.targets.append(a["href"][1:])
        if "src" in a or (tag == "link" and "href" in a):
            self.external_resources.append(tag)
        if tag == "script" and a.get("id") == "data":
            self.payload = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.payload = False

    def handle_data(self, s):
        if self.payload:
            self.data.append(s)


class Tests(unittest.TestCase):
    @unittest.skipUnless(
        (build.ROOT / "results/rejection/summary.json").exists(), "waiting on rejection study"
    )
    def test_all_label_feedback_display(self):
        report = build.collect(preview=True)["rejection"]
        self.assertEqual(set(report["selected"]), {"mean", "recent", "scalar"})
        self.assertEqual(len(report["test"]), 11)
        base = report["test"]["frozen"]["correct"]
        for d in report["test"].values():
            self.assertEqual(d["correct"], base + d["fixed"] - d["broken"])
            self.assertTrue(0 <= d["macro"] <= 1)

    @unittest.skipUnless(
        (build.ROOT / "results/reserve/summary.json").exists(), "waiting for reserve"
    )
    def test_display_uses_the_same_ridge_baseline(self):
        x = build.collect(preview=True)
        self.assertEqual(
            x["ridge"]["test"]["s0"]["correct"], x["rejection"]["test"]["ridge"]["correct"]
        )
        self.assertEqual(x["ridge"]["selected"], 5)
        self.assertEqual(x["reserve"]["cases"], 2327)
        s = x["reserve"]["test"]
        self.assertEqual(
            s["quarter"]["correct"] - s["frozen"]["correct"],
            s["quarter"]["fixed"] - s["quarter"]["broken"],
        )

    def test_fully_local_preview_and_all_targets(self):
        p = Parser()
        page = build.render(preview=True).decode("utf8")
        p.feed(page)
        self.assertEqual(p.external_resources, [])
        self.assertEqual(len(p.ids), len(set(p.ids)))
        self.assertEqual(set(p.targets) - set(p.ids), set())
        data = json.loads("".join(p.data))
        self.assertEqual(len(data["episode"]["cases"]), 40)
        self.assertEqual(data["episode"]["hand"][0], 8)
        self.assertNotIn("%%ENGINE%%", page)
        self.assertNotIn("%%DATA%%", page)
        self.assertNotIn(str(Path.home()), page)

    @unittest.skipUnless(
        (build.ROOT / "results/choice/summary.json").exists(), "waiting on choice test"
    )
    def test_model_choice_panel(self):
        x = build.choice_panel()
        info = x["info"]
        self.assertEqual(len(x["trails"]), 1024)
        self.assertEqual(len(set(r[0] for r in x["trails"])), 1024)
        self.assertEqual(len(x["pairs"]), 16)
        self.assertEqual(len({k for p in x["pairs"] for k in p}), 26)
        for ix, method in enumerate(x["fields"]):
            count = info["methods"][method]
            self.assertEqual(
                count["correct"],
                info["methods"]["caller"]["correct"] + count["fixed"] - count["broken"],
            )
            for _, _, general, picks, replies in x["trails"]:
                if picks[ix] == 16:
                    self.assertEqual(general, replies[ix])
                else:
                    self.assertIn(replies[ix], x["pairs"][picks[ix]])
        self.assertEqual(
            sum(t[3][2] != t[3][3] for t in x["trails"]), info["cases"] - info["cal_agreement"]
        )

    def test_paired_prediction_changes(self):
        d = build.changed_cases()
        self.assertEqual([len(d[k]) for k in ("fixed", "broke")], [242, 64])
        for name in ["fixed", "broke"]:
            for seed, idx, y, base, hive, shared in d[name]:
                self.assertIn(seed, [11, 23, 37, 53, 71])
                self.assertLess(y, 16)
                self.assertLess(idx, 400)
                self.assertEqual(base == y, name == "broke")
                self.assertEqual(hive == y, name == "fixed")
                self.assertIn(shared, range(20))

    @unittest.skipUnless((build.ROOT / "results/coverage/scores.csv").exists(), "pending coverage")
    def test_label_chart(self):
        records = [r for m in build.per_label()["384"] for r in m]
        self.assertEqual(len(records), 80)
        self.assertEqual(sum(r["fixes"] > r["losses"] for r in records), 62)
        self.assertEqual(sum(r["fixes"] for r in records), 1443)
        self.assertEqual(sum(r["losses"] for r in records), 127)
        self.assertEqual(sum(r["total"] for r in records), 12000)

    def test_feedback_grid(self):
        for corpus in ("clinc", "massive"):
            if not (build.ROOT / f"stress/{corpus}.tsv").exists():
                continue
            data = build.feedback(corpus)
            self.assertEqual(
                [(x["coverage"], x["error"]) for x in data["cells"]],
                [(v, r) for v in (0.125, 0.5, 1.0) for r in (0.0, 0.1, 0.25, 0.5)],
            )
            self.assertTrue(all(c["low"] <= c["macro"] <= c["high"] for c in data["cells"]))
            curve = data["progress"]["blocks"]
            self.assertEqual(len(curve), 12)
            self.assertEqual(len(set(curve[0].values())), 1)
            if corpus == "clinc":
                self.assertEqual(sum(r["confirmed"] - r["frozen"] for r in curve), 846)
                self.assertAlmostEqual(data["cells"][5]["macro"], 0.649270833)
            else:
                s = build.load("results/replication/summary.json")["summary"]["scores"]
                self.assertAlmostEqual(data["cells"][8]["macro"], s["confirmed"]["macro"])
                self.assertAlmostEqual(data["cells"][8]["micro"], s["confirmed"]["active"])

    @unittest.skipUnless((build.ROOT / "results/oncall/summary.json").exists(), "pending oncall")
    def test_trace_and_chart_agree(self):
        from replay import trace

        d = build.load("results/oncall/summary.json")
        tools = build.tool_detail()
        self.assertEqual(len(tools), d["tools"])
        for k in ("calls", "fixed", "broken"):
            self.assertEqual(sum(t[k] for t in tools), d["methods"]["writer_checked"][k])
        for slot, t in enumerate(tools):
            a, b = trace(d, slot), trace(d, slot, True)
            self.assertEqual(len(b), t["uses"] + 5)
            self.assertEqual(len(a), t["calls"] + 5)
            self.assertEqual(a[-1], b[-1])
        for bad in [-1, len(tools)]:
            with self.assertRaises(ValueError):
                trace(d, bad)

    def test_aggregates(self):
        self.assertAlmostEqual(build.stage_scores("calibrated")["hive"][0], 0.46)
        self.assertAlmostEqual(build.stage_scores("online")["centroid"][0], 0.615)
        self.assertAlmostEqual(build.stage_scores("heads")["confirmed"][1], 0.7375)


if __name__ == "__main__":
    unittest.main()
