"""Verify the new comment sample's score archive using no external packages."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_metastep as previous
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_metastep as previous

ROOT = previous.ROOT
PATH = ROOT / "results/single"
LOCK = "5e933fbd26627385a4b9c9216550e6ad1c364f79733d81995a2633ad8b3cc3f7"
PIN = "a3e22d7f7dcfb92e26f9668db964e4d389183c5403221c12464be43028d00249"
load, fields, items, same = previous.load, previous.fields, previous.items, previous.same
real, integer, require = previous.real, previous.integer, previous.require


def protocol():
    previous.protocol()
    plan = load(PATH / "lock.json", LOCK)
    inputs = plan["inputs"]
    same(
        [inputs["update"], inputs["earlier"], inputs["handoff"]],
        [previous.LOCK, previous.PIN, previous.prior.LOCK],
        "Control panels",
    )
    same(
        plan["data"],
        "a9caedcbc58d04e268b39f9471ee18a3d4b087ef7e9a80940b435b332a4f2c57",
        "Cohort ID",
    )
    same(
        inputs["files"],
        {
            n: sha256((ROOT / "single" / n).read_bytes()).hexdigest()
            for n in ("study.py", "source.py", "outcome.py", "design.md")
        },
        "Registered method",
    )
    sig = sha256()
    for name in (
        "perspective/capture.py",
        "perspective/data.py",
        "direct/run.py",
        "hive/extract.py",
        "hive/online_data.py",
        "hive/intent_data.py",
    ):
        sig.update((ROOT / name).read_text(encoding="utf8").encode())
    same(inputs["capture"], sig.hexdigest(), "Activation recipe")
    return inputs


def group(row, methods):
    fields(row, ["n", "sessions", *methods], "Reader block")
    n = integer(row["n"], range(1, 4953), "Judgments")
    count = integer(row["sessions"], range(1, n + 1), "Batches")
    require(32 * (count - 4) < n <= 32 * count, "Invalid number of sessions")
    for m in methods:
        good, bad = items(row[m], 2, "Assignment arms")
        in_house = m == "shared" or m.startswith("fresh")
        for record, multiple in ((good, 1), (bad, 66)):
            loss, hits, calls = items(record, 3, "Measurements")
            real(loss, "Loss")
            integer(hits, range(n * multiple + 1), "Correct")
            integer(calls, range(n * multiple + 1), "Specialist requests")
            if in_house:
                require(calls == 0, "Unexpected call")
            elif m.startswith("guard"):
                require(calls >= count * multiple, "Missing initial call")
            else:
                require(calls == n * multiple, "Full coverage")
        if in_house:
            require(abs(good[0] * 66 - bad[0]) < 1e-5, "Wrong loss replication")
            require(good[1] * 66 == bad[1], "Different answer despite no call")


def verify():
    plan = protocol()
    data = load(PATH / "summary.json", PIN)
    fields(data, "lock features groups summary", "Sample")
    fields(data["groups"], ("every", "quarter"), "Feedback")
    same(data["lock"], LOCK, "Study inputs")
    f = data["features"]
    require(len(f) == 64 and all(c in "0123456789abcdef" for c in f), "Feature record")
    reducer = runpy.run_path(str(ROOT / "single/outcome.py"))
    same(
        [
            list(reducer["METHODS"]),
            [list(x) for x in reducer["PAIRS"]],
            reducer["DRAWS"],
            reducer["SEED"],
        ],
        [plan["methods"], plan["paired"], plan["draws"], plan["bootstrap"]],
        "Reduction",
    )
    new = {}
    for k, rows in data["groups"].items():
        for row in items(rows, plan["groups"], "Sample groups"):
            group(row, plan["methods"])
        require(sum(r["n"] for r in rows) == plan["new"] == 4952, "New targets")
        new[k] = reducer["report"](rows)
        for name in ("guard_dense", "static"):
            expected = sum(66 * r[name][0][1] + r[name][1][1] for r in rows) / (132 * 4952)
            require(
                abs(expected - new[k]["tables"]["half"][name]["accuracy"]) < 1e-10, "Arm weights"
            )
    for left, right in zip(data["groups"]["every"], data["groups"]["quarter"], strict=True):
        for m in ("shared", "call", "static", "sessions", "n"):
            same(left[m], right[m], "Different controls")
    same(new, data["summary"], "Recomputed effects")
    return new


if __name__ == "__main__":
    try:
        archive = verify()
    except (TypeError, KeyError, ValueError, IndexError, OverflowError, OSError) as exc:
        sys.exit(f"Separate sample check failed. {exc}")
    print(f"Verified 4,952 judgments in {archive['every']['episodes']} simulated sessions.")
    for mode in ("every", "quarter"):
        effect = archive[mode]["effects"]["guard_dense_over_static"]
        print(
            f"{mode}   {effect[0][0]:+.6f} nats saved   {effect[1][0]:+.3f} pp   {effect[2][0]:.2f}% calls skipped"
        )
