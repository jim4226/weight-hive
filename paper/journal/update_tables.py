"""Regenerate the opening example, plot coordinates and budget table from archived counts.

Pass the repository root. Without --write, reports any mismatch and does not
change files. Decimal formatting uses round-half-up for tabulated values.
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_discovery import MODELS, analyze, histories, read  # noqa: E402

NAMES = ("Qwen 0.5B", "SmolLM2 360M", "Qwen 1.5B")
ROWS = [
    ("Checked vote", "checked", 48),
    ("Vote alone", "model", 32),
    ("Checked counts", "rule_checked", 48),
    ("Checked random vote", "random_checked", 32),
    ("Checked share", "share_checked", 32),
    ("Always share", "share", 16),
    ("Always fork", "fork", 16),
    ("Always fork", "local48", 48),
    ("Vote with initial model", "frozen_checked", 48),
    ("Train the vote", "student", 48),
    ("Check agreement", "agreement", 16),
    ("Fit own labels", "blind", 0),
]


def example(study):
    """Reconstruct the three immediate outcomes at the first actual shared update."""
    history = next(histories(study, "large"))
    t = next(i for i, e in enumerate(history) if e["action"] == 1)
    e = history[t]
    # No earlier event changed the parent, so all earlier post-decision
    # counts are their still-current counts at the start of this offer.
    before, after = read(study, "large-counts")["runs"][0]["old"][1][:2]
    private = sum(score for event, score in zip(history[:t], after[:t], strict=True)
                  if event["action"] == 2)
    earlier = sum(after[:t]) - private
    if (t != 4 or e["exposed"] != 3 or e["masked"] != 6 or
            e["decision"][2:] != [8, 12, 13, 13, 8, 14, 12, 13] or before[t] != 24 or
            after[t] != 33 or e["earlier"] != -11 or earlier != 83 or private != 40):
        raise ValueError("Opening example changed")
    rows = []
    for action, x, y, gain, new, old in (
        ("Keep", "u", "u", "0", before[t], earlier),
        ("Share", "v", "v", r"g+r_{\rm old}", after[t], earlier + e["earlier"]),
        ("Fork", "v", "u", "g", after[t], earlier),
    ):
        r = [action, f"${x}$", f"${y}$", f"${gain}$", new, old, private, new + old + private]
        rows.append(" & ".join(map(str, r)) + r" \\")
    return "\n".join(rows) + "\n"


def figure(study):
    lines = []
    for key, name, start in zip(MODELS, NAMES, ("0", "9.8", "19.6"), strict=True):
        bins = analyze(study, key)["all_if_shared_by_audit"]
        points = " ".join("(%d,%.4f)" % (gain + 4, b["pct"]) for gain, b in bins.items())
        lines.append("\\riskseries{" + start + "}{" + name + "}{" + points + "}")
    return "\n".join(lines) + "\n"


def fixed(value):
    return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def table(study):
    stats = [read(study, key + "-stats") for key in MODELS]
    rows = []
    for label, code, budget in ROWS:
        columns = [label, str(budget)]
        for result in stats:
            if code == "local48":
                saved, change = 44, 0
            else:
                saved = result["decisions"][code]["kept"][2] / 80
                series = result["new"][code]
                change = series[-1] - series[0]
            sign = "+" if change > 0 else ""
            columns.extend([fixed(saved), "$" + sign + fixed(change) + "$", fixed(result["final"][code])])
        rows.append(" & ".join(columns) + r" \\")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.repository / "results" / "prospect"
    for filename, generate in (
        ("example-data.tex", example), ("risk-data.tex", figure), ("policy-data.tex", table)
    ):
        target = HERE / filename
        data = generate(root)
        if args.write:
            target.write_bytes(data.encode("utf-8"))
        if data != target.read_text(encoding="utf-8"):
            raise ValueError("Check " + filename)
        print(filename, "matches")
