"""Inspect the learned updater's frozen choices, control paths and paired effects."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_handoff as prior
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_handoff as prior

ROOT = prior.ROOT
PATH = ROOT / "results/metastep"
LOCK = "d933db797f295ec9ffc10f78e80be7314e669d25008d5b8095d584c2b5290bd5"
PIN = "4fa2c7502696f44c037bb2c957ff843f85de4d8d1ed8555ed3e119d7a238d42c"
load, same, fields = prior.load, prior.same, prior.fields
items, require, integer, real = prior.items, prior.require, prior.integer, prior.real


def protocol():
    prior_lock = prior.protocol()
    locked = load(PATH / "lock.json", LOCK)
    fields(locked, "inputs validation matrices torch", "Fit")
    p = locked["inputs"]
    same(
        [p["session"], p["baseline"], p["initial"]],
        [prior.LOCK, prior.PIN, prior_lock["selection"]["rate"]],
        "Prior",
    )
    same(
        p["files"],
        {
            k: sha256((ROOT / "metastep" / k).read_bytes()).hexdigest()
            for k in ("fit.py", "design.md", "online.py", "outcome.py", "study.py")
        },
        "Meta update",
    )
    fields(locked["validation"], "scalar diagonal dense", "Learned structures")
    base = prior_lock["selection"]
    value = base["fresh_loss"][prior_lock["inputs"]["rate"].index(p["initial"])]
    for r in locked["validation"].values():
        fields(r, "chosen loss", "Validation grid")
        grid = items(r["loss"], len(p["steps"]), "Checkpoints")
        for x in grid:
            real(x, "Validation loss")
        require(abs(grid[0] - value) < 1e-9, "Different warm start")
        same(r["chosen"], p["steps"][grid.index(min(grid))], "Epoch selection")
    return p


def row(record, control, methods):
    fields(record, ["n", *methods], "Learned method report")
    same(record["n"], control["judgments"], "Retained rows")
    for name in methods:
        correct, other = items(record[name], 2, "Arms")
        branch = name.split("_")[0]
        for obs, tag, mult in ((correct, "right", 1), (other, "wrong", 66)):
            loss, hits, calls = items(obs, 3, "Values")
            n = mult * record["n"]
            real(loss, "Loss")
            integer(hits, range(n + 1), "Correct predictions")
            integer(calls, range(n + 1), "Calls")
            if branch == "fresh":
                require(calls == 0, "Temporary head should run independently")
            else:
                require(calls >= mult * control["sessions"], "Every first request calls")
            if name.endswith("_fixed"):
                source = [p[tag][branch] for p in control["stages"].values()]
                require(abs(sum(s[0] for s in source) - loss) < 1e-5, "Old loss changed")
                same(
                    [sum(s[i] for s in source) for i in (1, 4)], [hits, calls], "Previous decisions"
                )
        if branch == "fresh":
            require(abs(correct[0] * 66 - other[0]) < 1e-5, "Unexpected dependence on supplied key")
            require(correct[1] * 66 == other[1], "Key affected top label")


def verify():
    info = protocol()
    prev = load(prior.PATH / "summary.json", prior.PIN)
    d = load(PATH / "summary.json", PIN)
    fields(d, "groups lock summary", "Replay")
    same(d["lock"], LOCK, "Plan")
    fields(d["groups"], prior.MODE, "Conditions")
    module = runpy.run_path(str(ROOT / "metastep/outcome.py"))
    same(
        [module["METHODS"], module["SEED"], module["DRAWS"]],
        [info["methods"], info["intervals"], info["draws"]],
        "Bootstrap",
    )
    replay = {}
    for mode in prior.MODE:
        panel = items(d["groups"][mode], 22, "Blocks")
        for a, b in zip(panel, prev["groups"][mode], strict=True):
            row(a, b, info["methods"])
        replay[mode] = module["summary"](panel)
        diff = replay[mode]["effects"]["fresh_dense_over_fresh_fixed"][0][0]
        expected = sum(r["fresh_fixed"][0][0] - r["fresh_dense"][0][0] for r in panel) / 32710
        require(abs(expected - diff) < 1e-10, "Primary contrast")
    same(replay, d["summary"], "Aggregate summary")
    return replay


if __name__ == "__main__":
    try:
        result = verify()
    except (ValueError, TypeError, OSError, KeyError, IndexError, OverflowError) as exc:
        sys.exit(f"Learned update check failed. {exc}")
    print(
        "Verified selection, prior baselines, and all contrasts in the learned update experiment."
    )
    for mode in prior.MODE:
        m = result[mode]["metrics"]
        gain = result[mode]["effects"]["fresh_dense_over_fresh_fixed"]
        print(
            f"{mode}  temporary head {gain[0][0]:+.6f} nats saved   {gain[1][0]:+.4f} pp   "
            f"adaptive with specialist {m['guard_dense']['half']['accuracy']:.3%}"
        )
