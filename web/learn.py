"""Build the session calculator entirely from the three published archives."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = ROOT / "docs/when-to-learn.html"
PINS = {
    "handoff": "1c01b74fec4ac5bb046ff388c109ece5653c153079cfe25fd1ed5c7b94275cbc",
    "metastep": "4fa2c7502696f44c037bb2c957ff843f85de4d8d1ed8555ed3e119d7a238d42c",
    "single": "a3e22d7f7dcfb92e26f9668db964e4d389183c5403221c12464be43028d00249",
}
BASE = ("shared", "call", "static", "guard")
LEARNED = ("fresh_dense", "guard_dense")


def load(study):
    raw = (ROOT / "results" / study / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != PINS[study]:
        raise ValueError(f"Unreviewed scores from {study}")
    return json.loads(raw)["summary"]


def series():
    data = {"old": {}, "new": {}}
    handoff, learned, single = map(load, ("handoff", "metastep", "single"))
    for period in ("every", "quarter"):
        earlier = data["old"][period] = {}
        separate = data["new"][period] = {}
        for name in BASE + LEARNED:
            earlier[name], separate[name] = [], []
            for arm in ("wrong", "right"):
                a = (
                    handoff[period]["all"][arm][name]
                    if name in BASE
                    else learned[period]["metrics"][name][arm]
                )
                b = single[period]["tables"][arm][name]
                earlier[name].append([a["accuracy"], a["loss"], a["call_rate"]])
                separate[name].append([b["accuracy"], b["nats"], b["call_rate"]])
    return data


def read(name):
    return (HERE / name).read_text(encoding="utf8")


def build():
    parts = {
        "DATA": json.dumps(series(), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
        "CODE": read("learn.js"),
        "CSS": read("decision.css") + "\n" + read("learn.css"),
    }
    page = re.sub(r"@@([A-Z]+)@@", lambda m: parts[m.group(1)], read("learn.html"))
    if "@@" in page:
        raise ValueError("Unresolved template field")
    return page.encode("utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    content = build()
    if p.parse_args().check:
        if DEST.read_bytes() != content:
            raise SystemExit("Rebuild the session calculator with python web/learn.py")
    else:
        DEST.write_bytes(content)
    print(DEST.name, len(content), "bytes")
