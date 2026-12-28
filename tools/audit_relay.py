"""Reconstruct all six call-budget comparisons without third-party modules."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_single as earlier
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_single as earlier

ROOT = earlier.ROOT
PATH = ROOT / "results/relay"
LOCK = "ec400d14f3325e5a68a1947b36cdcbe320b1391dd4c06148b314fa563114b0ef"
PIN = "95f459616a4a4071543a8c20d061340f0241413c5a1910eba68f7ce7bdd051e4"
fields, items, load, same = earlier.fields, earlier.items, earlier.load, earlier.same
real, integer, require = earlier.real, earlier.integer, earlier.require


def protocol():
    earlier.protocol()
    spec = load(PATH / "lock.json", LOCK)
    for name, sig in spec["files"].items():
        same(sha256((ROOT / "relay" / name).read_bytes()).hexdigest(), sig, "Policy source")
    for name, sig in spec["prior"].items():
        same(sha256((ROOT / name).read_bytes()).hexdigest(), sig, "Reference source")
    r = runpy.run_path(str(ROOT / "relay/outcome.py"))
    same(
        [spec[k] for k in ("methods", "effects", "schedule", "margins", "draws", "seed")],
        [
            list(r["METHODS"]),
            [list(a) for a in r["PAIRS"]],
            r["SCHEDULES"],
            r["MARGINS"],
            r["DRAWS"],
            r["SEED"],
        ],
        "Locked contrasts",
    )
    return r


def check_row(row, methods):
    fields(row, ["n", "sessions", *methods], "Policy totals")
    n = integer(row["n"], range(1, 32711), "Answers")
    s = integer(row["sessions"], range(1, n + 1), "Sessions")
    require(32 * (s - 4) < n <= 32 * s, "Impossible number of sessions")
    for name in methods:
        a, b = items(row[name], 2, "Arms")
        for values, k in ((a, 1), (b, 66)):
            loss, hits, calls = items(values, 3, "Metrics")
            real(loss, "NLL")
            require(loss >= 0, "Negative loss")
            integer(hits, range(k * n + 1), "Hits")
            integer(calls, range(k * n + 1), "Requests")
            if name == "local":
                same(calls, 0, "Call without a specialist")
            elif name in ("once", "simple", "drop", "repeat"):
                same(calls, s * k, "One call per session")
            elif name in ("four", "disagree"):
                require(s * k <= calls <= 4 * s * k, "Four-call limit")
            else:
                require(calls >= s * k, "Missing first calls")
        if name == "local":
            same(66 * a[1], b[1], "Local predictions depend on the key")
            require(abs(66 * a[0] - b[0]) < 1e-5, "Local loss depends on the key")


def reference(row, control, mode, source):
    same(row["n"], control.get("n", control.get("judgments")), "Session lengths")
    if "sessions" in control:
        same(row["sessions"], control["sessions"], "Number of sessions")
    for name, method in (("live", "guard_dense"), ("local", "fresh_dense")):
        key = method if mode != "silent" else ("static" if name == "live" else "shared")
        for j, tag in enumerate(("right", "wrong")):
            now = row[name][j]
            if source == "original" and mode == "silent":
                ref = [
                    sum(v[tag][key][index] for v in control["stages"].values())
                    for index in (0, 1, 4)
                ]
            else:
                ref = control[key][j]
            same(now[1:], ref[1:], "Prior hits and calls")
            require(abs(now[0] - ref[0]) < 1e-5, "Baseline loss")


def verify():
    r = protocol()
    archive = load(PATH / "summary.json", PIN)
    fields(archive, ("lock", "groups", "summary"), "Budget replay")
    same(archive["lock"], LOCK, "Methods changed")
    old = earlier.previous
    refs = {
        k: load(m.PATH / "summary.json", m.PIN)["groups"]
        for k, m in (("additional", earlier), ("original", old), ("fixed", old.prior))
    }
    fields(archive["groups"], ("original", "additional"), "Samples")
    rebuilt = {}
    for cohort, measured in archive["groups"].items():
        held = cohort == "additional"
        rebuilt[cohort] = {}
        fields(measured, r["SCHEDULES"], "Feedback rates")
        for mode, rows in measured.items():
            ref = refs["fixed" if not held and mode == "silent" else cohort]
            baseline = ref["every" if mode == "silent" else mode]
            items(rows, 20 if held else 22, "Number of groups")
            for row, control in zip(rows, baseline, strict=True):
                check_row(row, r["METHODS"])
                reference(row, control, mode, cohort)
            out = rebuilt[cohort][mode] = r["report"](rows)
            same([out["n"], out["sessions"]], [4952, 192] if held else [32710, 1057], "Cohort size")
            for method in r["METHODS"]:
                hit = sum(x[method][0][1] * 66 + x[method][1][1] for x in rows)
                expected = hit / (132 * out["n"])
                score = out["tables"]["half"][method]
                require(abs(expected - score["accuracy"]) < 1e-10, "Key weighting")
    same(rebuilt, archive["summary"], "Recomputed paired intervals")
    return rebuilt


if __name__ == "__main__":
    try:
        raw = verify()
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError) as exc:
        sys.exit(f"Call budget check failed. {exc}")
    for sample, periods in raw.items():
        for name, v in periods.items():
            t = v["tables"]["half"]
            print(
                f"{sample} {name}   {t['once']['accuracy']:.3%} single call, "
                f"{t['live']['accuracy']:.3%} live, {t['once']['calls']:.0f} vs "
                f"{t['live']['calls']:.1f} expected calls"
            )
