"""Build a GitHub-readable dot plot of the speech comparison from recorded scores."""

import argparse
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "placement.svg"
DATA = ROOT / "results" / "speech"


def figure():
    base = json.loads((DATA / "summary.json").read_bytes())
    vote = json.loads((DATA / "rotation.json").read_bytes())
    rows = base["rows"]
    colors = ["#943F25", "#00634F", "#254A51", "#254A51", "#00634F"]
    policies = [
        ("Original vote", "self"),
        ("Adjusted vote", "centered"),
        ("Use local specialists", "call"),
        ("Choose by validation", "count"),
        ("Share every update", "write"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="970" height="390" viewBox="0 0 970 390" role="img" aria-labelledby="title desc">',
        '<title id="title">What changed when the model got feedback?</title>',
        '<desc id="desc">Each row shows accuracy on the same held-out speech transcripts. The original vote left the model unchanged. Adjusting that vote helped. Sharing all corrections scored highest on this set.</desc>',
        '<rect width="970" height="390" rx="18" fill="#f5f6f1"/>',
    ]

    def label(x, y, text, size=16, fill="#102f33", align="start", bold=False):
        weight = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-family="Arial,sans-serif" font-weight="{weight}" fill="{fill}">{text}</text>'
        )

    def px(score):
        return round(265 + (score - 84) * 84, 2)

    label(28, 37, "WEIGHT HIVE     /     14 LANGUAGE VARIETIES", 14, "#00634F", bold=True)
    label(28, 76, f"Which changes helped on {rows:,} held-out requests?", 28, bold=True)
    svg.append('<rect x="16" y="291" width="938" height="40" rx="9" fill="#D4EAE0"/>')
    for i in range(84, 90):
        x = px(i)
        label(x, 114, f"{i}%", 14, "#3D5758", "middle")
        svg.append(f'<path d="M{x} 124 V331" stroke="#C1CECA"/>')
    label(28, 114, "Decision rule", 14, "#3D5758", bold=True)
    label(825, 114, "Accuracy", 14, "#3D5758", "end", True)
    label(938, 114, "Extra calls", 14, "#3D5758", "end", True)
    for i, (name, key) in enumerate(policies):
        source = vote if key == "centered" else base
        score = source["correct"][key] / rows
        if not 0.84 < score < 0.89:
            raise ValueError("Choose a new scale for this result")
        calls = source["calls"][key]
        y = 147 + i * 41
        bold = i == 4
        label(28, y + 6, name, 17, bold=bold)
        label(825, y + 6, f"{score:.2%}", 17, align="end", bold=bold)
        label(938, y + 6, f"{calls:,}", 17, align="end", bold=bold)
        svg.append(
            f'<circle cx="{px(100 * score)}" cy="{y}" r="8" fill="{colors[i]}" stroke="#FFFFFF" stroke-width="2"/>'
        )
    label(
        28,
        364,
        "MInDS-14   /   Same labeled feedback. Calls count extra local corrections at test time.",
        16,
        "#3D5758",
    )
    svg.append("</svg>")
    return ("\n".join(svg) + "\n").encode("utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if cli.parse_args().check:
        if DEST.read_bytes() != figure():
            raise SystemExit("Rebuild with python -I -S web/placement.py")
    else:
        DEST.write_bytes(figure())
    print("Verified", DEST.name)
