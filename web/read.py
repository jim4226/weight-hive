"""Render an offline, shareable comparison of the interrupted-reading runs."""

import argparse
from html import escape
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DESTINATION = ROOT / "docs" / "when-to-read.html"
SCORES = ROOT / "results" / "articles" / "summary.json"

# Stable display labels keep the selectors in the same order as the analysis.
LABELS = {
    "leave": "No change",
    "local": "Article specialist",
    "shared": "Shared update",
    "shared_loud": "Larger shared update",
    "neighbor": "Wrong specialist",
    "race": "Choose per round",
    "signal": "Choose per token",
    "memory": "Memory",
    "mixed": "Memory + edit",
    "tuned_memory": "Adaptive memory",
    "tuned_mixed": "Adaptive memory + edit",
    "retain": "Full text",
    "retain_edit": "Full text + edit",
    "retain_memory": "Full text + memory",
}


def assemble(data):
    n = data["targets"]
    if set(data["methods"]) != set(LABELS) or (n, data["groups"]) != (73728, 96):
        raise ValueError("Unexpected scope for the reading report")
    attrs = []
    for key, comp in data["comparisons"].items():
        a, b = key.split("_over_")
        for metric, sign in (("nats", -1), ("accuracy", 1)):
            diff = sign * (data["methods"][a][metric] - data["methods"][b][metric])
            if abs(diff - comp[metric]["gain"]) > 1e-9:
                raise ValueError("Contrast orientation changed")
        attrs.append(
            f'<option value="{escape(key)}">{escape(LABELS[a])} vs {escape(LABELS[b])}</option>'
        )
    # One row per group and policy. Leave all source strings out of the page.
    group_rows = []
    for record in data["records"]:
        a, b = [turn["methods"] for turn in record["turns"]]
        group_rows.append({k: [a[k][0] + b[k][0], a[k][1] + b[k][1]] for k in LABELS})
    if len(group_rows) != data["groups"]:
        raise ValueError("Missing records")
    rows = []
    for key, label in LABELS.items():
        d = data["methods"][key]
        if (
            abs(sum(x[key][0] for x in group_rows) / n - d["nats"]) > 1e-9
            or sum(x[key][1] for x in group_rows) != d["correct"]
            or (d["correct"] - data["methods"]["leave"]["correct"]) != d["repaired"] - d["broken"]
        ):
            raise ValueError(f"Score mismatch for {key}")
        rows.append(
            f'<tr id="row-{key}"><th scope="row">{escape(label)}</th>'
            f"<td>{d['nats']:.4f}</td><td>{math.exp(d['nats']):.2f}</td>"
            f"<td>{d['accuracy']:.2%}</td><td>{d['correct']:,}</td>"
            f"<td>{d['repaired']:,}</td><td>{d['broken']:,}</td></tr>"
        )
    info = dict(
        labels=LABELS,
        methods=data["methods"],
        pairs=data["comparisons"],
        rows=group_rows,
        size=n // len(group_rows),
    )
    primary = info["pairs"]["local_over_shared"]["nats"]
    change = (1 - math.exp(-primary["gain"])) * 100
    header = f"{abs(change):.2f}%"
    direction = "lower" if change > 0 else "higher" if change < 0 else "unchanged"
    return dict(
        DATA=json.dumps(info, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        ROWS="".join(rows),
        OPTIONS="".join(attrs),
        RELATIVE=header,
        DIRECTION=direction,
        EFFECT=f"{primary['gain']:.5f}".replace("-", "−"),
        BOUNDS=f"{primary['low']:+.5f} to {primary['high']:+.5f}".replace("-", "−"),
        LOCAL=f"{data['methods']['local']['correct']:,}",
        SHARED=f"{data['methods']['shared']['correct']:,}",
        MASS=f"{data['choices']['mean_memory_mass']:.1%}",
        COUNTS=", ".join(f"{k:,}" for k in data["choices"]["signal_tokens"]),
        ROUNDS=", ".join(str(k) for k in data["choices"]["race_blocks"]),
    )


def render(data):
    def load(name):
        return (HERE / name).read_text(encoding="utf-8")

    page = load("read.html")
    fields = dict(
        **assemble(data), CSS=load("decision.css") + "\n" + load("read.css"), JS=load("read.js")
    )
    for key, value in fields.items():
        tag = "@@" + key + "@@"
        if page.count(tag) != 1:
            raise ValueError(f"Wrong number of {key} tags")
        page = page.replace(tag, value)
    if re.search(r"@@[A-Z_]+@@", page):
        raise ValueError("Unfilled template fields")
    return page.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render(json.loads(SCORES.read_bytes()))
    if args.check:
        if DESTINATION.read_bytes() != content:
            raise SystemExit("Offline reading report is out of date")
    else:
        DESTINATION.write_bytes(content)
    print("Reading report checked, 96 paired groups.")
