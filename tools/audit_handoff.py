"""No external dependencies. Check the simulated 67-key session decisions."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_veto as util
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_veto as util

ROOT = util.ROOT
PATH = ROOT / "results/handoff"
LOCK = "804cd7ca818ed1a45fbcb846151a6943c3a002bd8ecd2e77b22233402abc7adb"
PIN = "1c01b74fec4ac5bb046ff388c109ece5653c153079cfe25fd1ed5c7b94275cbc"
METHODS = "shared call static fresh uniform two pick guard_two three guard".split()
BANDS = ("first4", "next12", "last16")
MODE = ("every", "quarter")
fields, require, items, same = util.fields, util.require, util.items, util.same
integer, real, load = util.integer, util.real, util.load


def protocol():
    locked = load(PATH / "lock.json", LOCK)
    fields(locked, "inputs selection", "Registration")
    p = locked["inputs"]
    same(
        p["files"],
        {
            k: sha256((ROOT / "handoff" / k).read_bytes()).hexdigest()
            for k in (
                "design.md",
                "policy.py",
                "engine.py",
                "study.py",
                "examples.py",
                "outcome.py",
            )
        },
        "Session code",
    )
    same(
        p["source"],
        {
            k: sha256((ROOT / "results/refit_reader" / k).read_bytes()).hexdigest()
            for k in ("summary.json", "lock.json")
        },
        "Prior record",
    )
    same(p["methods"], METHODS, "Forecast methods")
    c = locked["selection"]
    fields(c, "n fraction rate static_loss fresh_loss", "Selection")
    require(c["n"] == 16396, "Incorrect validation size")
    for loss, grid, chosen in (
        ("static_loss", "weight", "fraction"),
        ("fresh_loss", "rate", "rate"),
    ):
        err = items(c[loss], len(p[grid]), "Validation grid")
        for x in err:
            real(x, "Mean loss")
        same(c[chosen], p[grid][err.index(min(err))], "Wrong validation selection")
    return locked


def validate_metric(observation, n, baseline, action):
    loss, hits, fixed, broken, calls = items(observation, 5, "Measurements")
    real(loss, "Loss")
    integer(hits, range(n + 1), "Hit count")
    integer(calls, range(n + 1), "Calls")
    integer(fixed, range(n - baseline + 1), "Repairs")
    integer(broken, range(baseline + 1), "Damage")
    require(hits == baseline + fixed - broken, "Repairs vs total")
    if action == "shared":
        require(fixed == broken == 0, "Identity")
    if action in ("shared", "fresh"):
        require(calls == 0, "An independent forecast should make no calls")
    elif action not in ("guard_two", "guard"):
        require(calls == n, "A full-coverage comparison lost calls")


def check_group(row, mode):
    fields(row, "sessions judgments stages", "Group")
    n = integer(row["judgments"], range(1, 32711), "Group count")
    count = integer(row["sessions"], range(1, n + 1), "Session count")
    require(32 * count >= n and 32 * (count - 4) < n, "Impossible short sessions")
    fields(row["stages"], BANDS, "Request bands")
    sizes = []
    for band, width in zip(BANDS, (4, 12, 16), strict=True):
        rec = row["stages"][band]
        fields(rec, "n right wrong", "Interval")
        m = integer(rec["n"], range(1, width * count + 1), "Band size")
        sizes.append(m)
        for key, mult in (("right", 1), ("wrong", 66)):
            fields(rec[key], METHODS, "Methods")
            baseline = integer(
                items(rec[key]["shared"], 5, "Reference")[1], range(m * mult + 1), "Reference hits"
            )
            for action in METHODS:
                validate_metric(rec[key][action], m * mult, baseline, action)
            if band == "first4":
                for action in ("guard", "guard_two"):
                    require(rec[key][action][4] >= count * mult, "Impossible skipped first calls")
                if mode == "quarter":
                    for a, b in (
                        ("fresh", "shared"),
                        ("guard", "three"),
                        ("three", "uniform"),
                        ("two", "guard_two"),
                        ("static", "two"),
                        ("pick", "shared"),
                    ):
                        x, y = rec[key][a], rec[key][b]
                        same(x[1:4], y[1:4], "Quarter predictions before first observation")
                        require(abs(x[0] - y[0]) < 1e-6, "Unexpected first feedback")
        for action in ("shared", "fresh"):
            x, y = rec["right"][action], rec["wrong"][action]
            require(abs(66 * x[0] - y[0]) < 1e-5, "Incorrect loss replication")
            same([66 * v for v in x[1:]], y[1:], "Unrelated profile changed forecast")
    require(sum(sizes) == n and sizes[0] >= count, "Lost judgments")


def verify():
    config = protocol()["inputs"]
    d = load(PATH / "summary.json", PIN)
    fields(d, "groups summary lock", "Report")
    same(d["lock"], LOCK, "Session recipe")
    fields(d["groups"], MODE, "Variants")
    for k in MODE:
        rows = items(d["groups"][k], 22, "Reader blocks")
        require(sum(r["judgments"] for r in rows) == 32710, "Wrong trial count")
        for r in rows:
            check_group(r, k)
    for a, b in zip(*(d["groups"][k] for k in MODE), strict=True):
        same([a["sessions"], a["judgments"]], [b["sessions"], b["judgments"]], "Session structure")
        for k in BANDS:
            for key in ("right", "wrong"):
                for method in ("shared", "call", "static"):
                    same(
                        a["stages"][k][key][method],
                        b["stages"][k][key][method],
                        "Changed fixed rule",
                    )
    module = runpy.run_path(str(ROOT / "handoff/outcome.py"))
    same(
        [module["DRAWS"], module["SEED"]],
        [config["draws"], config["interval_seed"]],
        "Bootstrap inputs",
    )
    summary = module["report"](d["groups"])
    same(summary, d["summary"], "Loss, accuracy, usage or intervals")
    reference = load(ROOT / "results/refit_reader/summary.json", config["source"]["summary.json"])
    for arm in MODE:
        tally = summary[arm]["all"]
        for action, prev in (("shared", "blind"), ("call", "all")):
            x, y = tally["right"][action], reference["methods"][prev]
            require(
                x["hits"] == y["correct"] and abs(x["loss"] - y["loss"]) < 1e-9, "Prior baseline"
            )
        for key in METHODS:
            a, b = tally["right"][key], tally["wrong"][key]
            for stat in ("loss", "accuracy", "call_rate"):
                estimated = 0.5 * (a[stat] + b[stat])
                require(abs(estimated - tally["half"][key][stat]) < 1e-10, "Mixture")
    return summary


if __name__ == "__main__":
    try:
        s = verify()
    except (KeyError, ValueError, TypeError, OSError, OverflowError, IndexError) as exc:
        sys.exit(f"Session audit failed. {exc}")
    print(f"Verified {s['every']['sessions']:,} simulated sessions across 32,710 judgments.")
    for condition in MODE:
        record = s[condition]
        mean = record["all"]["half"]["guard"]
        change = record["tests"]["guard_over_static"]
        print(
            f"{condition}  accuracy {mean['accuracy']:.3%}  saved {change['loss'][0]:+.5f} nats"
            f"  calls skipped {1 - mean['call_rate']:.3%}"
        )
