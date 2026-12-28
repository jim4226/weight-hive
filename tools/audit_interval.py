"""Verify the interval study's archive, counts and timing conclusions offline."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PIN = "3cf59f325f50dc29642e0de64f6c569d0bfccb1283c966ac3c969776712e952e"
FILES = (
    "interval/guard.py",
    "interval/run.py",
    "interval/check.cpp",
    "interval/design.md",
    "perspective/runner.py",
    "perspective/next.cpp",
    "perspective/bench.cpp",
    "perspective/certify.py",
    "perspective/margins.py",
    "results/reader/speed.json",
    "results/dispatch/summary.json",
    "results/single/summary.json",
)
MODES = ("live", "top3", "bucket", "tight")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(a, previous):
    check(a["modes"] == list(MODES) and a["seed"] == 934092, "Changed mode or shuffle")
    names = {"original": 32710, "refit": 32710, "additional": 4952}
    check(set(a["results"]) == set(names), "Required comparisons")
    for name, n in names.items():
        r = a["results"][name]
        c = r["calls"]
        check(set(c) == set(MODES), "Methods changed")
        check(
            r["heads"] == 67 and r["n"] == n and r["disagreements"] == 0,
            "Identity or decision mismatch",
        )
        check(all(type(v) is int for v in [r["changed"], *c.values()]), "Counts must be integers")
        check(0 <= r["changed"] <= c["top3"] <= c["live"] <= n, "Previous policy accounting")
        check(r["changed"] <= c["tight"] <= c["bucket"] <= c["live"], "Invalid full-call counts")
        if name == "original":
            check(
                c["top3"] == previous["calls"]["runner"]
                and c["live"] == previous["calls"]["enabled"]
                and r["changed"] == previous["label_changes"],
                "Original identity",
            )
        else:
            check(c["live"] == n, "Refitted comparisons must enable all readers")
        check(
            set(r["screened"]) == set(r["partial_pairs"]) == set(MODES[2:]), "Missing read counts"
        )
        check(r["screened"]["tight"] == r["screened"]["bucket"], "Different prechecks")
        for mode in MODES[2:]:
            screened = r["screened"][mode]
            pairs = r["partial_pairs"][mode]
            check(
                type(screened) is int
                and type(pairs) is int
                and c[mode] <= screened <= c["live"]
                and screened <= pairs <= 27 * screened,
                "Impossible number of column comparisons",
            )
        check(len(r["elapsed_ns"]) == 16, "Incomplete timing")
        for block in r["elapsed_ns"]:
            check(
                len(block) == 4 and all(type(x) is int and x > 0 for x in block), "Invalid duration"
            )


def report(r, mode):
    i = MODES.index(mode)
    t = r["elapsed_ns"]
    c = r["calls"]
    return dict(
        ns=median(v[i] for v in t) / r["n"],
        ratio=median(v[1] / v[i] for v in t),
        wins=sum(v[i] < v[1] for v in t),
        vs_live=median(v[0] / v[i] for v in t),
        saved=1 - c[mode] / c["top3"] if c["top3"] else 0,
        extra=c[mode] - r["changed"],
    )


def main():
    raw = (ROOT / "results/interval/summary.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN, "Changed timing archive")
    a = json.loads(raw)
    check(
        a["files"] == {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES},
        "Changed inputs or code",
    )
    validate(a, json.loads((ROOT / "results/reader/speed.json").read_bytes()))
    for name, r in a["results"].items():
        for mode in MODES:
            s = report(r, mode)
            print(
                f"{name} {mode}: {r['calls'][mode]:,} full calls ({s['extra']} above floor), "
                f"{s['ns']:.1f} ns/request, {s['vs_live']:.3f}x vs live, {s['ratio']:.3f}x vs top three, "
                f"{s['wins']}/16 faster blocks vs top three"
            )
    p = a["results"]["original"]
    success = (
        report(p, "tight")["ns"] < report(p, "top3")["ns"]
        and p["calls"]["tight"] < p["calls"]["top3"]
    )
    print(f"Verified interval routing on three replays. Original goals met: {success}")


if __name__ == "__main__":
    main()
