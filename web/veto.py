"""Build a local report with no network or runtime dependencies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "results/veto"
DEST = ROOT / "docs/when-to-trust.html"
SIG = "ac4db53239fb8a006ea62f51f41066a10c84c92cc12282bcf75946a02b042247"


def read(name):
    return (HERE / name).read_text(encoding="utf8")


def build():
    raw = (SOURCE / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != SIG:
        raise ValueError("Unreviewed scores")
    doc = json.loads(raw)
    data = dict(
        cut=json.loads((SOURCE / "lock.json").read_bytes())["cutoff"],
        summary={part: doc["summary"][part]["methods"] for part in ("new", "returning", "all")},
        samples=[],
    )
    for domain in ("manuals", "articles"):
        for group, rows in enumerate(doc["groups"][domain], 1):
            for r in rows:
                sample = {
                    k: r[k]
                    for k in (
                        "nearest",
                        "best",
                        "owner",
                        "gains",
                        "extra",
                        "start",
                        "mass",
                        "switches",
                        "final",
                    )
                }
                sample.update(
                    domain=domain,
                    group=group,
                    out={
                        k: v
                        for k, v in r["metrics"].items()
                        if k
                        in (
                            "leave",
                            "write",
                            "call",
                            "forced",
                            "preview",
                            "revisit",
                            "all",
                            "all_write",
                        )
                    },
                )
                data["samples"].append(sample)
    values = {
        "DATA": json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
        "CODE": read("veto.js"),
        "CSS": read("decision.css") + "\n" + read("veto.css"),
    }
    doc = re.sub(r"@@([A-Z]+)@@", lambda m: values[m.group(1)], read("veto.html"))
    if "@@" in doc:
        raise ValueError("Unresolved template")
    return doc.encode("utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    page = build()
    if p.parse_args().check:
        if DEST.read_bytes() != page:
            raise SystemExit("Rebuild the history replay with python web/veto.py")
    else:
        DEST.write_bytes(page)
    print(DEST.name, len(page), "bytes")
