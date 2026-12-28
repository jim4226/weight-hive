"""Build a portable call-budget explorer with one paired uncertainty band per policy."""

from hashlib import sha256
from math import fsum
from pathlib import Path
from random import Random
import argparse
import json
import re

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
OUT = ROOT / "docs/call-budget.html"
PINS = {
    "relay": "95f459616a4a4071543a8c20d061340f0241413c5a1910eba68f7ce7bdd051e4",
    "carry": "853a287d5d9ea14876623d0710d3cc5622f19cf2c8876a9a050c8a1e02060636",
}
REPS = 10000


def archive(which):
    b = (ROOT / "results" / which / "summary.json").read_bytes()
    if sha256(b).hexdigest() != PINS[which]:
        raise ValueError("Unrecognized results")
    return json.loads(b)["groups"]


def collapse(rows, direct):
    names = [k for k in rows[0] if k not in ("n", "sessions")]
    count = sum(r["n"] for r in rows)
    rng = Random(91012)
    draws = [[rng.randrange(len(rows)) for _ in rows] for _ in range(REPS)]
    sizes = [sum(rows[i]["n"] for i in ix) for ix in draws]

    def values(r, k):
        if direct:
            hits, _, calls = r[k]
            return hits, calls, 0
        a, b = r[k]
        return tuple((a[i] + b[i] / 66) / 2 for i in (1, 2, 0))

    result = {}
    for name in names:
        v = [values(r, name) for r in rows]
        hits, calls, loss = [fsum(a) for a in zip(*v, strict=True)]
        difference = [a[0] - values(r, "live")[0] for a, r in zip(v, rows, strict=True)]
        bounds = sorted(
            100 * fsum(map(difference.__getitem__, ix)) / n
            for ix, n in zip(draws, sizes, strict=True)
        )
        result[name] = {
            "accuracy": 100 * hits / count,
            "calls": 1000 * calls / count,
            "diff": 100 * fsum(difference) / count,
            "lo": bounds[REPS // 40],
            "hi": bounds[-1 - REPS // 40],
            "loss": None if direct else loss / count,
        }
    return {"n": count, "sessions": sum(r["sessions"] for r in rows), "rows": result}


def data():
    relay, carry = map(archive, ("relay", "carry"))
    tables = {}
    for source in ("additional", "original"):
        for schedule in ("every", "quarter", "silent"):
            pairs = zip(carry[source][schedule], relay[source][schedule], strict=True)
            groups = []
            for row, prev in pairs:
                if (row["n"], row["sessions"]) != (prev["n"], prev["sessions"]):
                    raise ValueError("Cohort mismatch")
                for name in ("once", "live"):
                    if any(
                        a[1:] != b[1:] or abs(a[0] - b[0]) > 1e-5
                        for a, b in zip(row[name], prev[name], strict=True)
                    ):
                        raise ValueError("Policy mismatch")
                groups.append(dict(prev, **row))
            tables[source + "_" + schedule] = collapse(groups, False)
    for domain in ("readers", "bank"):
        tables[domain] = collapse(carry[domain], True)
    return tables


def build():
    def text(name):
        return (WEB / name).read_text(encoding="utf8")

    parts = {
        "CSS": text("decision.css") + "\n" + text("budget.css"),
        "JS": text("budget.js"),
        "DATA": json.dumps(data(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    }
    page = re.sub(r"@@([A-Z]+)@@", lambda m: parts[m.group(1)], text("budget.html"))
    if "@@" in page:
        raise ValueError("Unresolved report slot")
    return page.encode("utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    contents = build()
    if p.parse_args().check:
        if OUT.read_bytes() != contents:
            raise SystemExit("Rebuild with python web/budget.py")
    else:
        OUT.write_bytes(contents)
    print(OUT.name, len(contents), "bytes")
