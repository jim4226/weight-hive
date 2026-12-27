"""Show the origin of the net top-token changes with the article name withheld."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "anonymous.svg"
STUDY = ROOT / "results" / "blind" / "summary.json"
NAMES = {
    "write": "Always write",
    "chosen": "Select the edit",
    "text": "Always use text",
    "text_gate": "Preview the text",
}


def render():
    d = json.loads(STUDY.read_bytes())
    m = d["methods"]
    base = m["leave"]
    assert_scope = (d["targets"], d["requests"], d["pairs"])
    if assert_scope != (29568, 308, 77):
        raise ValueError("Study inputs changed")
    items = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 436" role="img" aria-labelledby="title desc">
<title id="title">How many extra next tokens did Qwen get right?</title>
<desc id="desc">Choosing whether to call the specialist lost one correct prediction on returning text and gained ten on unfamiliar text compared with sharing. Previewing the text helped more.</desc>
<rect width="1060" height="436" fill="#f8f7f1" rx="18"/>
<g font-family="Segoe UI,Arial,sans-serif" fill="#14332d">
<text x="34" y="51" font-size="31" font-weight="600">What did each decision change?</text>
<text x="34" y="86" fill="#465d57" font-size="20">Extra correct next tokens against a fresh start. Each column covers 14,784 predictions.</text>
<path d="M34 147H1026 M34 262H1026 M34 379H1026" stroke="#c2cec3"/>
<g font-size="18" font-weight="600"><text x="34" y="130">Action</text><text x="270" y="130">Returning text</text><text x="619" y="130">Unfamiliar text</text><text x="1025" y="130" text-anchor="end">Total</text></g>
<path d="M271 147V379 M786 147V379" stroke="#6e857c"/>"""
    ]

    def label(value):
        return f"{value:+d}".replace("-", "−")

    for row, (key, name) in enumerate(NAMES.items()):
        y = 178 + row * 57
        arr = m[key]
        changes = [
            int(arr[k]["correct"] - base[k]["correct"])
            for k in ("returning", "unfamiliar", "overall")
        ]
        if sum(changes[:2]) != changes[2] or not 0 <= changes[0] <= 900 or abs(changes[1]) > 150:
            raise ValueError("Bar beyond plotting area")
        items.append(f'<text x="34" y="{y + 6}" font-size="21">{name}</text>')
        for val, x, zoom in [(changes[0], 271, 0.263), (changes[1], 786, 0.76)]:
            w = abs(val) * zoom
            color = "#00614b" if val >= 0 else "#984018"
            start = x if val >= 0 else x - w
            anchor = "start" if val >= 0 else "end"
            number = x + w + 11 if val >= 0 else x - w - 11
            items.append(
                f'<rect x="{start:.2f}" y="{y - 10}" width="{w:.2f}" height="20" rx="2" fill="{color}"/>'
            )
            items.append(
                f'<text x="{number:.2f}" y="{y + 7}" font-size="20" text-anchor="{anchor}" fill="{color}">{label(val)}</text>'
            )
        items.append(
            f'<text x="1025" y="{y + 7}" text-anchor="end" font-size="23" font-weight="600">{label(changes[2])}</text>'
        )
    items.append("""<text x="34" y="412" font-size="17" fill="#465d57">Each column has its own scale. Positive values are gains. The primary test used log loss.</text>
</g>
</svg>
""")
    return "\n".join(items).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    b = render()
    if args.check:
        if OUTPUT.read_bytes() != b:
            raise SystemExit("Unexpected anonymous comparison figure")
    else:
        OUTPUT.write_bytes(b)
    print("Anonymous score figure checked.")
