"""Regenerate the short illustrated brief with ReportLab and locally installed fonts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

BASE = Path(__file__).resolve().parents[1]
GH = "https://github.com/jim4226/weight-hive"
BLOB = GH + "/blob/main/"
INK, DIM, SEA, FOX = "#132F2B", "#435E59", "#00614B", "#993F20"
PAPER, MIST, RULE, WHITE = "#FBFAF6", "#DEEEE7", "#BED1C7", "#FFFFFF"
W, H = 612, 792
L, R = 44, 568


def data(name):
    return json.loads((BASE / "results" / name).read_bytes())


class Brief:
    def __init__(self, output, fonts):
        for name, file in (
            ("Body", "segoeui"),
            ("Bold", "segoeuib"),
            ("Serif", "georgia"),
            ("Em", "georgiai"),
        ):
            fm.registerFont(TTFont(name, str(fonts / (file + ".ttf"))))
        self.pdf = canvas.Canvas(str(output), pagesize=(W, H), invariant=True, pageCompression=1)
        self.pdf.setTitle("Weight Hive | Who should inherit a correction?")
        self.pdf.setAuthor("Jaron Mohammed")
        self.pdf.setCreator("Weight Hive")
        self.pdf.setSubject(
            "A measured comparison of shared changes, local specialists and reading context"
        )

    def label(self, x, y, text, size=11, font="Body", color=INK, align="left", limit=None):
        c = self.pdf
        length = fm.stringWidth(text, font, size)
        if limit is not None and length > limit:
            raise ValueError((text, length, limit))
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        method = {"left": c.drawString, "right": c.drawRightString, "mid": c.drawCentredString}
        method[align](x, H - y, text)
        return length

    def lines(self, x, y, width, text, maxlines, size=11, lead=15.5, font="Body", color=INK):
        parts = simpleSplit(text, font, size, width)
        if len(parts) > maxlines:
            raise ValueError((text, len(parts), maxlines, parts))
        for line in parts:
            self.label(x, y, line, size, font, color, limit=width + 0.1)
            y += lead

    def rect(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, color=RULE, width=0.7):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, H - y, u, H - v)

    def dot(self, x, y, r, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, H - y, r, fill=1, stroke=0)

    def link(self, x, y, txt, url):
        length = self.label(x, y, txt, 9, "Bold", SEA)
        self.line(x, y + 2.7, x + length, y + 2.7, SEA, 0.45)
        self.pdf.linkURL(url, (x, H - y - 5, x + length, H - y + 11), relative=0, thickness=0)
        return x + length + 22

    def start(self, n, section, title, intro):
        self.rect(0, 0, W, H, PAPER)
        # Four sources and the one projected direction common to them.
        for dx, dy in ((0, 0), (12, 0), (6, -6), (6, 6)):
            self.dot(L + 3 + dx, 37 + dy, 2.85, SEA)
        self.label(L + 26, 40, "WEIGHT HIVE", 10, "Bold", SEA)
        self.label(L + 117, 40, "/    " + section, 9.5, "Bold", DIM)
        self.label(R, 40, f"{n:02d}   /   03", 10, "Bold", DIM, "right")
        self.line(L, 55, R, 55, SEA, 1)
        self.label(L, 103, title, 28, "Serif", INK, limit=524)
        self.lines(L, 133, 515, intro, 3, 12.5, 17.5, "Body", DIM)

    def end(self, links):
        self.line(L, 735, R, 735)
        last = self.link(L, 755, "Code and results", GH)
        for label, path in links:
            last = self.link(last, 755, label, BLOB + path)
        if last > 470:
            raise ValueError("Links too long")
        self.label(R, 755, "Jaron Mohammed", 9.6, "Em", DIM, "right")
        self.pdf.showPage()

    def interval(self, x, y, mean, lo, hi, color, scale):
        a, b = x + lo * scale, x + hi * scale
        self.line(a, y, b, y, color, 1.5)
        self.line(a, y - 3, a, y + 3, color, 1.25)
        self.line(b, y - 3, b, y + 3, color, 1.25)
        self.dot(x + mean * scale, y, 4.4, color)

    def sharing(self):
        record = data("reader/placement.json")
        self.start(
            1,
            "ONE CORRECTION",
            "Who should inherit a correction?",
            "Sharing a banking correction helped when the router missed a match. Sharing one reader’s judgment of a comment hurt predictions for other readers. How do you know which kind of correction you have?",
        )
        self.label(L, 204, "Apply the same weight change in two places", 16, "Serif")
        self.lines(
            L,
            227,
            524,
            "Write it into the shared model for every request, or call it as a specialist just for the group that supplied it. In this scenario, half the requests match that group. The router recognizes three quarters of matches and makes no false calls.",
            3,
            11.2,
            15.5,
        )
        self.rect(L, 282, 524, 27, INK)
        for x, s in (
            (56, "Test"),
            (317, "Unchanged"),
            (434, "Write for all"),
            (556, "Call for group"),
        ):
            self.label(x, 300, s, 9.5, "Bold", WHITE, "left" if x == 56 else "right")
        for i, (key, caption, win) in enumerate(
            (
                ("banking", "14 banking locales", "write"),
                ("readers", "67 individual readers", "call"),
            )
        ):
            yy = 309 + i * 34
            self.rect(L, yy, 524, 34, WHITE)
            self.rect(339 if i == 0 else 453, yy, 115, 34, MIST)
            self.label(56, yy + 22, caption, 11, "Bold")
            for x, k in ((317, "leave"), (434, "write"), (556, "call")):
                val = record[key]["programs"][k]["accuracy"]
                self.label(
                    x,
                    yy + 22,
                    f"{val:.2%}",
                    12,
                    "Bold" if k == win else "Body",
                    SEA if k == win else INK,
                    "right",
                )
            self.line(L, yy + 34, R, yy + 34)
        self.label(
            L,
            396,
            "Expected accuracy with one proposed change, before charging for tool calls.",
            9.6,
            "Body",
            DIM,
        )
        self.label(L, 436, "What happened on everyone else’s requests?", 16, "Serif")
        self.label(
            L,
            456,
            "Accuracy change in percentage points when the proposed correction is applied.",
            10.3,
            "Body",
            DIM,
        )
        center, scale = 373, 27
        for tick in (-5, 0, 5):
            xx = center + scale * tick
            self.line(xx, 483, xx, 591, SEA if tick == 0 else RULE, 0.75)
            self.label(xx, 478, f"{tick:+}" if tick else "0", 9, "Body", DIM, "mid")
        for i, key in enumerate(("banking", "readers")):
            for j, side in enumerate(("matching", "unrelated")):
                yy = 497 + 58 * i + 22 * j
                v = record[key]["intervals"][side]
                tint = SEA if v["gain"] >= 0 else FOX
                if j == 0:
                    self.label(L, yy + 4, ("Banking", "Readers")[i], 10.8, "Bold")
                self.label(117, yy + 4, ("Own group", "Other groups")[j], 10.5, "Body", DIM)
                self.interval(
                    center, yy, *(100 * v[t] for t in ("gain", "low", "high")), tint, scale
                )
                self.label(R, yy + 4, f"{v['gain'] * 100:+.2f}", 10.8, "Bold", tint, "right")
        self.label(
            L,
            612,
            "Bars show 95% paired intervals from 10,000 resamples of 2,650 recording groups or 10,199 comments.",
            9.25,
            "Body",
            DIM,
            limit=524,
        )
        self.rect(L, 634, 524, 81, MIST)
        self.label(59, 656, "A rule to try on your own traffic", 12.6, "Bold", SEA)
        self.lines(
            59,
            677,
            488,
            "Share a correction if the extra fixes on missed calls outweigh the mistakes it introduces elsewhere. Keep personal preferences local. Leave the model alone when neither option earns its cost.",
            3,
            10.8,
            14.3,
        )
        self.end(
            (("Study design", "perspective/placement.md"), ("Traffic calculator", "docs/decide.md"))
        )

    def tools(self):
        s = data("shelf/summary.json")["summary"]
        rows = s["methods"]
        self.start(
            2,
            "FOUR SPECIALISTS",
            "What if the source is unknown?",
            "We gave Qwen2.5-0.5B-Instruct four Python manuals at a time and hid the source of each new passage. It saw 32 tokens before predicting the next 96. A third of the requests came from two other manuals in each group.",
        )
        self.label(L, 205, "A correction can fix one answer and spoil another", 16, "Serif")
        self.lines(
            L,
            228,
            524,
            "Across 396 requests and 38,016 predictions, each update came from the same model’s own earlier prediction errors. The call policy chose one of four updates by similarity, with an option to skip all four.",
            3,
            11.2,
            15.5,
        )
        self.rect(L, 279, 524, 27, INK)
        for x, s in (
            (56, "Policy"),
            (279, "Fixed"),
            (347, "Spoiled"),
            (413, "Net"),
            (484, "Correct"),
            (556, "Accuracy"),
        ):
            self.label(x, 297, s, 9.5, "Bold", WHITE, "left" if x == 56 else "right")
        for i, (k, label) in enumerate(
            (
                ("leave", "Unchanged"),
                ("shared", "Write all four"),
                ("tools", "Call by similarity"),
                ("text_preview", "Preview and read the text"),
            )
        ):
            r = rows[k]["all"]
            yy = 306 + 34 * i
            self.rect(L, yy, 524, 34, MIST if i == 3 else WHITE)
            self.label(56, yy + 22, label, 10.7, "Bold")
            for x, v in zip(
                (279, 347, 413, 484, 556),
                (
                    f"{r['repaired']:,}",
                    f"{r['spoiled']:,}",
                    f"{r['repaired'] - r['spoiled']:+,}" if i else "0",
                    f"{r['correct']:,}",
                    f"{r['accuracy']:.2%}",
                ),
                strict=True,
            ):
                self.label(
                    x,
                    yy + 22,
                    v,
                    10.7,
                    "Bold" if x == 413 else "Body",
                    SEA if x == 413 else INK,
                    "right",
                )
            self.line(L, yy + 34, R, yy + 34)
        self.label(
            L,
            461,
            "Fixed and spoiled counts compare top predictions with those of the unchanged model.",
            9.5,
            "Body",
            DIM,
        )
        for y, number, heading, detail in [
            (
                498,
                "31 / 33",
                "Groups where calling beat writing on loss",
                "Calling gave more probability to the actual token on average. The margin was 0.01121 nats per token (95% interval 0.00818 to 0.01484). Its 32 extra top choices were within sampling uncertainty.",
            ),
            (
                581,
                "+11",
                "Extra correct answers from a more flexible policy",
                "Choosing separately for each correction offered no clear advantage over three simple policies. With some changes installed and 186 calls, live inference reproduced all 38,016 top choices of the replay.",
            ),
            (
                663,
                "+1,481",
                "Extra correct answers from keeping the source text",
                "We replayed the visible prefix against each history and could decline all four. That extra computation bought 3.90 accuracy points over the base. Adding the selected source’s update then cost 34 correct answers.",
            ),
        ]:
            self.label(L, y + 5, number, 20.5, "Serif", SEA, limit=91)
            self.label(150, y, heading, 11.6, "Bold", INK, limit=418)
            self.lines(150, y + 18, 416, detail, 4, 10.5, 13.7, "Body", DIM)
        self.end((("Manuals study", "shelf/README.md"), ("Live check", "shelf/service.md")))

    def sizes(self):
        results = data("dose/summary.json")["summary"]
        all_scores = results["all"]
        pair = all_scores["contrasts"]["call_over_write"]
        self.start(
            3,
            "MATCHED WEIGHT CHANGES",
            "Could a smaller edit explain it?",
            "Writing four corrections can move the model farther than calling one. We scaled both updates to the same matrix norm, forced a decision on each request, and tested later passages from 138 manuals and 138 articles.",
        )
        self.label(L, 205, "How much did specialist calls save?", 16, "Serif")
        self.lines(
            L,
            226,
            516,
            "This test compares the closest specialist with the sum of all four edits. Positive values favor calling. Lower loss means the model put more probability on the tokens it actually saw.",
            3,
            10.8,
            15,
        )
        stats = [results[k]["contrasts"]["call_over_write"] for k in ("manuals", "articles", "all")]
        extent = max(abs(v) for st in stats for v in st["ci_nats"])
        maximum = next(
            t
            for t in (
                0.0005,
                0.001,
                0.002,
                0.003,
                0.004,
                0.005,
                0.006,
                0.008,
                0.01,
                0.015,
                0.02,
                0.04,
                0.06,
                0.1,
                0.2,
                0.5,
                1,
            )
            if t > extent
        )
        center, scale = 265, 102 / maximum
        self.rect(L, 264, 524, 156, WHITE)
        self.rect(L, 373, 524, 41, MIST)
        for mult in (-1, 0, 1):
            x = center + mult * 102
            self.line(x, 295, x, 410, SEA if mult == 0 else RULE, 0.7)
            self.label(x, 286, f"{mult * maximum:+.3g}" if mult else "0", 9, "Body", DIM, "mid")
        self.label(556, 286, "Nats per token  /  95% interval", 9.6, "Bold", DIM, "right")
        for i, st in enumerate(stats):
            y = 317 + 38 * i
            self.label(56, y + 4, ("Manuals", "Articles", "Combined")[i], 11, "Bold")
            color = SEA if st["nats"] > 0 else FOX
            lo, hi = st["ci_nats"]
            self.interval(center, y, st["nats"], lo, hi, color, scale)
            self.label(
                556,
                y + 4,
                f"{st['nats']:+.5f}   [{lo:+.5f}, {hi:+.5f}]",
                10,
                "Bold" if i == 2 else "Body",
                INK,
                "right",
                limit=168,
            )
        self.lines(
            L,
            440,
            524,
            "The combined result was the prespecified comparison. Intervals use 10,000 paired draws of intact groups within each source. A specialist bank still stores four directions and runs a router.",
            2,
            9.6,
            13.4,
            "Body",
            DIM,
        )
        self.label(
            L,
            492,
            f"Calling gained {pair['net']} correct answers on balance",
            15.6,
            "Serif",
            INK,
            limit=524,
        )
        self.lines(
            L,
            514,
            520,
            f"The specialist got {all_scores['methods']['call']['all']['correct']:,} right out of {all_scores['targets']:,}. Sharing got {all_scores['methods']['write']['all']['correct']:,}. All three loss intervals include zero. Scaling down the sum of four corrections saved 0.00606 nats per token. Test the size of an edit before investing in a router.",
            3,
            11.1,
            15.3,
        )
        self.label(
            L,
            584,
            "Letting the model back off helped with large edits",
            15.6,
            "Serif",
            INK,
            limit=524,
        )
        self.lines(
            L,
            606,
            520,
            "Reducing a strong specialist’s influence after poor predictions recovered 158 answers. Starting at half strength came within 23. The bigger improvement came from reading the closest text. It gained 1,288 answers on returning sources but lost 88 on unfamiliar ones.",
            3,
            11.1,
            15.3,
        )
        self.rect(L, 657, 524, 61, INK)
        self.lines(
            L + 13,
            677,
            500,
            "These experiments score a small language model on observed continuations. Some documents recur at later positions and pretraining overlap is unknown. The tests measure next-token prediction with externally specified learning rules.",
            3,
            10.3,
            14,
            "Body",
            WHITE,
        )
        self.end(
            (
                ("Locked design", "dose/design.md"),
                ("Results", "dose/README.md"),
                ("Reproduce", "dose/reproduce.md"),
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", ".")) / "Fonts")
    p.add_argument("--output", type=Path, default=BASE / "docs/decision-brief.pdf")
    args = p.parse_args()
    b = Brief(args.output, args.fonts)
    b.sharing()
    b.tools()
    b.sizes()
    b.pdf.save()


if __name__ == "__main__":
    main()
