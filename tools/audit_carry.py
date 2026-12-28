"""Recompute reuse decisions and paired offline scores using the standard library."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import sys
import runpy

if __package__:
    from . import audit_relay as previous
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_relay as previous

ROOT = previous.ROOT
PATH = ROOT / "results/carry"
LOCK = "40f44400bad2efbfe2c876c4de3fbba072637ff5f83501635ecbecf0f259f0d2"
PIN = "853a287d5d9ea14876623d0710d3cc5622f19cf2c8876a9a050c8a1e02060636"
fields, items, load, same = previous.fields, previous.items, previous.load, previous.same
real, integer, require = previous.real, previous.integer, previous.require


def protocol():
    previous.protocol()
    meta = load(PATH / "lock.json", LOCK)
    plan = meta["plan"]
    for key, folder in (("sources", ROOT / "carry"), ("references", ROOT)):
        for name, val in plan[key].items():
            same(sha256((folder / name).read_bytes()).hexdigest(), val, "Frozen file")
    code = runpy.run_path(str(ROOT / "carry/outcome.py"))
    same(
        [plan["methods"], plan["effects"], plan["periods"], plan["seed"], plan["draws"]],
        [
            list(code["METHODS"]),
            [list(t) for t in code["TESTS"]],
            code["RATES"],
            code["SEED"],
            code["DRAWS"],
        ],
        "Method lock",
    )
    for key, n, folds in (("bank", 1139, 14), ("readers", 16396, 67)):
        rec = meta["calibration"][key]
        same((rec["pairs"], rec["keys"]), (n, folds), "Historical examples")
        for statistic in ("retention", "width"):
            a, b, c = items(rec[statistic], 3, "Training range")
            require(
                0 <= a <= b <= c and (statistic == "width" or c <= 1), "Bad training statistics"
            )
    return code


def budget(n, s, method, calls):
    integer(calls, range(n + 1), "Requests")
    if method in ("shared", "prior"):
        same(calls, 0, "Unexpected specialist")
    elif method in ("once", "unshrunk", "carry"):
        same(calls, s, "Expected one request per session")
    elif method == "retry":
        require(s <= calls <= 4 * s, "Budget exceeded")
    else:
        require(calls >= s, "First call is missing")


def group(row, methods, ref=None):
    native = ref is None
    names = (*methods, "shared") if native else methods
    fields(row, ["n", "sessions", *names], "Group totals")
    n = integer(row["n"], range(1, 32711), "Count")
    s = integer(row["sessions"], range(1, n + 1), "Sessions")
    require(32 * (s - 4) < n <= 32 * s, "Session length limit")
    if native:
        for m in names:
            hits, diff, calls = items(row[m], 3, "Direct scores")
            integer(hits, range(n + 1), "Hits")
            integer(diff, range(n + 1), "Top changes")
            require(abs(hits - row["live"][0]) <= diff, "Changed hits without changing a decision")
            budget(n, s, m, calls)
        same(row["live"][1:], [0, n], "Failed live comparison")
        for m in ("carry", "unshrunk", "once", "retry", "gate"):
            require(row[m][1] <= n - row[m][2], "Live answer lost on a specialist call")
    else:
        same([n, s], [ref["n"], ref["sessions"]], "Prior sessions")
        for m in names:
            for i, scores in enumerate(items(row[m], 2, "Arms")):
                loss, hits, calls = items(scores, 3, "Arm values")
                real(loss, "NLL")
                require(loss >= 0, "Negative loss")
                k = (1, 66)[i]
                integer(hits, range(n * k + 1), "Correct")
                budget(n * k, s * k, m, calls)
                if m in ("live", "once"):
                    before = ref[m][i]
                    same(scores[1:], before[1:], "Earlier counts")
                    require(abs(loss - before[0]) <= 1e-5, "Earlier loss")


def verify():
    rules = protocol()
    base = load(previous.PATH / "summary.json", previous.PIN)["groups"]
    report = load(PATH / "summary.json", PIN)
    fields(report, ["lock", "groups", "summary"], "Results")
    same(report["lock"], LOCK, "Protocol")
    data = report["groups"]
    fields(data, ["additional", "original", "bank", "readers"], "Experiments")
    result = {}
    for key in ("original", "additional"):
        fields(data[key], rules["RATES"], "Schedules")
        result[key] = {}
        for name, rows in data[key].items():
            for actual, prior in zip(rows, base[key][name], strict=True):
                group(actual, rules["METHODS"], prior)
            measured = rules["stats"](rows)
            same(measured["n"], 32710 if key == "original" else 4952, "Sample")
            for method, totals in measured["methods"].items():
                weighted = sum(66 * r[method][0][2] + r[method][1][2] for r in rows)
                require(abs(weighted / 132 - totals["calls"]) < 1e-7, "Assignment weighting")
            result[key][name] = measured
    for key, n, clusters, shared, live in (
        ("bank", 2658, 14, 2257, 2332),
        ("readers", 32710, 22, 14299, 16289),
    ):
        rows = items(data[key], clusters, "Groups")
        for row in rows:
            group(row, rules["METHODS"])
        agg = rules["stats"](rows, direct=True)
        same(agg["n"], n, "Transfer sample")
        for k, score in (("shared", shared), ("live", live)):
            require(agg["methods"][k]["correct"] == score, "Changed reference")
        result[key] = agg
    same(result, report["summary"], "Recomputed tables and intervals")
    return result


if __name__ == "__main__":
    try:
        results = verify()
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError) as exc:
        sys.exit(f"Adaptive reuse check failed. {exc}")
    for key in ("additional", "original", "bank", "readers"):
        totals = results[key]
        if key in ("additional", "original"):
            totals = totals["every"]
        r = totals["methods"]
        print(
            f"{key} {totals['n']:,}   once {r['once']['accuracy']:.3%}   carry {r['carry']['accuracy']:.3%}   "
            f"selective {r['gate']['accuracy']:.3%}   live {r['live']['accuracy']:.3%}"
        )
