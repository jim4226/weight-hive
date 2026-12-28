"""Generate an offline decision replay using the published shelf scores."""

from pathlib import Path
from html import escape
import json
import re
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = ROOT / "docs/who-inherits.html"
SCORES = ROOT / "results/shelf/summary.json"
LABELS = {
    "leave": "Unchanged Qwen",
    "shared": "Share all four",
    "tools": "Call by prefix similarity",
    "simple": "Simple three-way rule",
    "chosen": "Decide per update",
    "online": "Reconsider after full feedback",
    "simple_online": "Three-way rule after feedback",
    "temporary": "Preview all weight combinations",
    "text_routed": "Read by prefix similarity",
    "text_lexical": "Read by token overlap",
    "text_preview": "Preview before reading",
    "hybrid": "Preview, read and apply the update",
}


def render(record):
    s = record["summary"]
    primary = s["comparisons"]["chosen_over_simple"]
    methods = {k: s["methods"][k] for k in LABELS}

    def count(k):
        return methods[k]["all"]["correct"]

    def pct(k):
        return f"{methods[k]['all']['accuracy']:.2%}"

    def interval(key, n):
        return " to ".join(f"{v:+.{n}f}".replace("-", "−") for v in primary[key])

    body = []
    for key, name in LABELS.items():
        gain = count(key) - count("leave")
        delta = f"{gain:+}".replace("-", "−") if gain else "0"
        loss = methods[key]["all"]["nats"]
        body.append(
            f'<tr data-policy="{key}"><th scope="row">{escape(name)}</th>'
            f"<td>{count(key):,}</td><td>{delta}</td><td>{loss:.4f}</td></tr>"
        )
    groups = [
        dict(
            chosen=r["decisions"]["chosen"][0],
            simple=r["decisions"]["simple"][0],
            owner=r["owner"],
            routing=r["routed"],
            table=r["weights"],
        )
        for r in record["rows"]
    ]
    data = json.dumps(
        dict(labels=LABELS, methods=methods, groups=groups),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    pick = "".join(
        f'<option value="{n}">{n + 1:02} / {len(groups)}</option>' for n in range(len(groups))
    )

    def read(file):
        return (HERE / file).read_text(encoding="utf-8")

    values = dict(
        CSS=read("decision.css") + "\n" + read("shelf.css"),
        JS=read("shelf.js"),
        DATA=data,
        PICKER=pick,
        BODY="\n".join(body),
        WINS=s["comparisons"]["tools_over_shared"]["wins"],
        PRIMARY=count("chosen") - count("simple"),
        CI=interval("ci_nats", 5),
        PP=interval("ci_pp", 3),
        GAIN=count("tools") - count("shared"),
        FRESH=pct("leave"),
        TEXT=pct("text_preview"),
        DEBIT=count("text_preview") - count("hybrid"),
    )
    page = read("shelf.html")
    for name, value in values.items():
        tag = "@@" + name + "@@"
        if page.count(tag) != 1:
            raise ValueError("Template error " + name)
        page = page.replace(tag, str(value))
    if re.search(r"@@[A-Z]+@@", page):
        raise ValueError("Unfilled template")
    return page.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    content = render(json.loads(SCORES.read_bytes()))
    if parser.parse_args().check:
        if content != DEST.read_bytes():
            raise SystemExit("Stale shelf report")
    else:
        DEST.write_bytes(content)
    print(f"Offline report covers 33 groups, {len(content):,} bytes")
