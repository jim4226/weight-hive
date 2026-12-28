"""Make a three-page field guide from Weight Hive's public study summaries."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import median

from brief import BASE, DIM, FOX, INK, L, MIST, R, RULE, SEA, WHITE, Brief, data


def signed(v, digits=2):
    return f"{v:+.{digits}f}".replace("-", "−")


class Findings(Brief):
    def __init__(self, output, fonts):
        super().__init__(output, fonts)
        self.pdf.setTitle("Weight Hive | When should a model change its weights?")
        self.pdf.setSubject("Transfer, temporary specialist copies and the cost of a call")

    def band(self, y, title, text, lines=3, height=90):
        self.rect(L, y, 524, height, MIST)
        self.rect(L, y, 3, height, SEA)
        self.label(59, y + 24, title, 12, "Bold", SEA, limit=491)
        self.lines(59, y + 44, 492, text, lines, 10.7, 15)

    def header(self, y, columns):
        self.rect(L, y, 524, 26, INK)
        for x, s in columns:
            self.label(x, y + 17.5, s, 9.5, "Bold", WHITE, "left" if x == 55 else "right")

    def placement(self):
        place = data("reader/placement.json")
        pulse = data("pulse/summary.json")["summary"]
        results = pulse["full"]["all"]
        diff = results["contrasts"]["call_over_write"]
        restored = (
            results["results"]["base"]["correct"]
            - pulse["reset"]["all"]["results"]["base"]["correct"]
        )
        self.start(
            1,
            "LEARNING FROM FEEDBACK",
            "Who should get the update?",
            "Each specialist stores a small change to one model’s weights. We tested emotion labels from 67 readers and banking requests from 14 locales.",
        )
        self.label(
            L, 201, "What happens when a correction reaches other people?", 15.8, "Serif", limit=524
        )
        self.lines(
            L,
            223,
            524,
            "Change in classification accuracy, in percentage points. Each dot compares a single proposed change with leaving the model alone. The lines show 95% paired bootstrap intervals.",
            2,
            10.7,
            15,
            "Body",
            DIM,
        )
        origin = 367
        scale = 27
        y = 276
        for tick in (-5, 0, 5):
            x = origin + scale * tick
            self.line(x, y - 8, x, y + 107, SEA if not tick else RULE, 0.7)
            self.label(x, y - 14, signed(tick, 0) if tick else "0", 9.3, "Bold", DIM, "mid")
        for i, (key, caption) in enumerate((("readers", "Readers"), ("banking", "Banking"))):
            for j, (side, name) in enumerate(
                (("matching", "Own group"), ("unrelated", "Other groups"))
            ):
                yy = y + 11 + 57 * i + 24 * j
                v = place[key]["intervals"][side]
                color = FOX if v["gain"] < 0 else SEA
                if j == 0:
                    self.label(L, yy + 4, caption, 11, "Bold")
                self.label(113, yy + 4, name, 10.7, "Body", DIM)
                self.interval(
                    origin, yy, *(100 * v[k] for k in ("gain", "low", "high")), color, scale
                )
                self.label(R, yy + 4, signed(100 * v["gain"]), 11.5, "Bold", color, "right")
        self.label(L, 409, "Would you share it or keep it local?", 16, "Serif")
        self.lines(
            L,
            431,
            524,
            "Suppose half the requests match the reader or locale that supplied a correction. The system recognizes three quarters of matches and makes no false calls. How often does it get the answer right?",
            2,
            10.8,
            15.5,
            "Body",
            DIM,
        )
        self.header(
            462, [(55, "Task"), (321, "Unchanged"), (435, "Shared edit"), (556, "Specialist")]
        )
        for i, (key, name, win) in enumerate(
            [("readers", "67 readers", "call"), ("banking", "14 banking locales", "write")]
        ):
            y = 488 + 29 * i
            self.rect(L, y, 524, 29, WHITE)
            self.rect(451 if not i else 337, y, 117 if not i else 114, 29, MIST)
            self.label(55, y + 19, name, 10.8, "Bold")
            for x, m in ((321, "leave"), (435, "write"), (556, "call")):
                self.label(
                    x,
                    y + 19,
                    f"{place[key]['programs'][m]['accuracy']:.2%}",
                    11,
                    "Bold" if m == win else "Body",
                    SEA if m == win else INK,
                    "right",
                )
            self.line(L, y + 29, R, y + 29)
        self.lines(
            L,
            565,
            524,
            "For banking, sharing covered missed lookups. For readers, applying a personal correction to other people was costly. Test both effects before promoting an edit to the shared model.",
            2,
            10.7,
            15,
            "Body",
            DIM,
        )
        self.band(
            605,
            "Do direct edits to a language model work as well?",
            f"We changed the last feed-forward layer of Qwen2.5-0.5B-Instruct as four texts arrived. Across {results['targets']:,} next-token guesses, separate updates got {diff['net']} more right than sharing. The accuracy difference was inconclusive. Keeping the earlier text helped more. The unchanged model got {restored:,} more right than when we reset context every 128 tokens.",
            4,
            111,
        )
        self.end(
            (
                ("Transfer study", "perspective/placement_results.md"),
                ("Qwen experiment", "pulse/README.md"),
                ("Methods", "docs/reproduce.md"),
            )
        )

    def sessions(self):
        s = data("single/summary.json")["summary"]["every"]
        p = s["tables"]["half"]
        c = data("carry/summary.json")["summary"]["additional"]["every"]
        t = c["methods"]
        effect = s["effects"]["guard_dense_over_static"][1]
        n = c["n"]
        live = t["live"]
        gate = t["gate"]
        if abs(p["guard_dense"]["accuracy"] - live["accuracy"]) > 1e-8:
            raise ValueError("Mismatched baselines")
        self.start(
            2,
            "WHEN THE PROFILE MIGHT BE WRONG",
            "Can the specialist earn a second call?",
            f"On {n:,} new comments, the model learned from each reader’s answer. It adjusted 28 temporary weights and stopped asking a specialist once its influence fell below 5%.",
        )
        self.label(
            L,
            198,
            "A test with real judgments and simulated routing errors",
            15.7,
            "Serif",
            limit=524,
        )
        self.lines(
            L,
            220,
            524,
            f"We simulated {c['sessions']} sessions of up to 32 comments from 62 returning readers. Each session had a 50% chance of getting the right profile, with the rest split evenly across 66 others. A temporary copy kept the part of a specialist’s correction that might apply again.",
            3,
            10.9,
            15.4,
            "Body",
            DIM,
        )
        self.header(277, [(55, "Strategy"), (361, "Accuracy"), (453, "Calls"), (556, "Log loss")])
        rows = [
            ("Fixed blend of shared and specialist", p["static"]),
            ("Local learning only", p["fresh_dense"]),
            ("Drop weak advice, fixed update", p["guard"]),
            ("Drop weak advice, learned update", live),
            ("Learned copy, one call per session", t["carry"]),
            ("Learned copy, ask again on close calls", gate),
        ]
        for i, (label, row) in enumerate(rows):
            y = 303 + i * 28
            self.rect(L, y, 524, 28, MIST if i in (3, 5) else WHITE)
            self.label(55, y + 18.5, label, 10.1, "Bold" if i in (3, 5) else "Body", limit=239)
            calls = row["calls"] if "calls" in row else n * row["call_rate"]
            for x, text in [
                (361, f"{row['accuracy']:.3%}"),
                (453, f"{calls:,.0f}"),
                (556, f"{row['nats']:.4f}"),
            ]:
                self.label(x, y + 18.5, text, 10.4, "Bold" if i in (3, 5) else "Body", INK, "right")
            self.line(L, y + 28, R, y + 28)
        self.label(
            L,
            488,
            "Lower log loss means better probability forecasts. Calls are rounded to the nearest whole request.",
            9.8,
            "Body",
            DIM,
            limit=524,
        )
        self.label(L, 521, "What held up on the new comments?", 16, "Serif")
        self.lines(
            L,
            543,
            524,
            f"The learned update beat the fixed blend by {effect[0]:.2f} percentage points (95% interval {effect[1]:.2f} to {effect[2]:.2f}) while making {1 - live['rate']:.2%} fewer calls. A fixed update came within 0.09 points. We found no clear accuracy advantage for learning the update rule.",
            3,
            10.9,
            15.5,
        )
        savings = 1 - gate["calls"] / live["calls"]
        ci = c["effects"]["gate_over_live"][1]
        self.band(
            605,
            "What if a call is expensive?",
            f"The follow-up reused these comments. Asking again on close decisions cut another {savings:.2%} of calls. The accuracy difference was {signed(ci[0], 3)} points (95% interval {signed(ci[1], 3)} to {signed(ci[2], 3)}), but log loss worsened. A single call per session lost {100 * (live['accuracy'] - t['carry']['accuracy']):.2f} points. Intervals resample 20 reader groups and hold session order fixed.",
            4,
            111,
        )
        self.end(
            (
                ("New comments", "single/README.md"),
                ("Reusing advice", "carry/README.md"),
                ("Raw scores", "results/carry/summary.json"),
            )
        )

    def cost(self):
        r = data("interval/summary.json")["results"]
        ref = r["original"]
        raw = ref["elapsed_ns"]
        ns = [median(b[i] for b in raw) / ref["n"] for i in range(4)]
        counts = list(ref["calls"].values())
        if list(ref["calls"]) != ["live", "top3", "bucket", "tight"]:
            raise ValueError("Check row labels")
        bank = data("dispatch/summary.json")["results"]["bank"]
        bank_ns = [median(b[i] for b in bank["elapsed_ns"]) / bank["n"] / 1000 for i in (0, 2)]
        self.start(
            3,
            "WHEN THE WEIGHTS ARE LOCAL",
            "Is it faster to ask less often?",
            "Can a specialist change the leading label? When we could rule out every rival using the scores and weights, we kept the leader. Otherwise we ran the full calculation.",
        )
        self.label(L, 200, "Every method returned the same 32,710 labels", 16, "Serif", limit=524)
        self.lines(
            L,
            223,
            524,
            "We used the correct reader profiles with no feedback. For each rival still in contention, the new check reads two columns of the local weight matrix. It bounds each contribution using a lookup table. The tighter version also does a few more arithmetic operations.",
            3,
            10.7,
            15.5,
            "Body",
            DIM,
        )
        self.label(L, 295, "DECISION RULE", 9, "Bold", DIM)
        self.label(206, 295, "MEDIAN NANOSECONDS PER REQUEST", 9, "Bold", DIM)
        self.label(R, 295, "FULL CALLS", 9, "Bold", DIM, "right")
        self.line(L, 305, R, 305)
        for i, label in enumerate(
            (
                "Every eligible call",
                "Earlier top-three check",
                "Coarse intervals",
                "Tight intervals",
            )
        ):
            y = 328 + 36 * i
            tint = DIM if i < 2 else SEA
            self.label(L, y + 4, label, 10.6, "Bold" if i >= 2 else "Body", INK, limit=149)
            width = 220 * ns[i] / max(ns)
            self.rect(206, y - 7, width, 14, tint)
            self.label(213 + width, y + 4, f"{ns[i]:.1f}", 10.4, "Bold", tint)
            self.label(R, y + 4, f"{counts[i]:,}", 11, "Bold", tint, "right")
        self.line(L, 458, R, 458)
        self.lines(
            L,
            476,
            524,
            "One CPU thread, 16 timed blocks per method. The clock includes partial checks and full fallbacks after shared scores are available. It excludes Qwen, setup, training and network time.",
            2,
            10,
            14,
            "Body",
            DIM,
        )
        self.label(L, 525, "When the faster check makes more calls", 16, "Serif")
        more = counts[2] - counts[3]
        additional = r["additional"]
        self.lines(
            L,
            547,
            524,
            f"The coarse check made {more} more full calls and still ran faster in every block. The tight check called only on the {counts[3]:,} judgments where the full calculation changed the leader. On the separate {additional['n']:,} comments it also matched every label, with {additional['calls']['tight']:,} full calls.",
            3,
            10.9,
            15.5,
        )
        loss = bank["methods"]["live"]["correct"] - bank["methods"]["gate"]["correct"]
        self.band(
            605,
            "Where the shortcut failed",
            f"The banking model used a different kind of specialist. The selective copy from page two cut full calls from {bank['n']:,} to {bank['methods']['gate']['calls']:,} and lost {loss} correct answers. Its extra work raised local time from {bank_ns[0]:.2f} to {bank_ns[1]:.2f} microseconds per request. Measure the overhead of deciding when to ask before counting a saved call as a speedup.",
            4,
            111,
        )
        self.end(
            (
                ("Timing study", "dispatch/README.md"),
                ("New check", "interval/README.md"),
                ("Derivation", "interval/design.md"),
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", ".")) / "Fonts")
    p.add_argument("--output", type=Path, default=BASE / "docs/findings.pdf")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    b = Findings(args.output, args.fonts)
    b.placement()
    b.sessions()
    b.cost()
    b.pdf.save()


if __name__ == "__main__":
    main()
