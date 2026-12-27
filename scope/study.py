"""Fit on training data, verify the lock and only then score new messages."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy

from direct.run import atomic_npz
from hive.intent_data import REVISION, digest

from .analysis import compare_predictions
from .capture import load, recipe
from .data import TRAIN, checked
from .edits import Batch, Head
from .fit import (
    batch,
    build,
    choose_references,
    fit,
    neighborhood,
    refs,
    task,
    training,
)
from .gate import Hybrid, compare, tune_policy
from .reuse import Reuse, Switch, features, linear
from .selection import Decision, targets

HERE = Path(__file__).resolve().parent
PROBLEMS = ("native", "conflict")


def write_new(file, value):
    with file.open("xb") as out:
        out.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def sources():
    h = hashlib.sha256()
    for path in (
        "protocol.md",
        "decision.md",
        "split.json",
        "analysis.py",
        "capture.py",
        "data.py",
        "edits.py",
        "fit.py",
        "gate.py",
        "reuse.py",
        "selection.py",
        "study.py",
    ):
        h.update((HERE / path).read_text(encoding="utf8").encode())
    return dict(
        code=h.hexdigest(),
        capture=recipe(),
        model=REVISION,
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


def bindings(cache):
    return {p: digest(cache / f"{p}.npz") for p in TRAIN}


def state_file(cache, problem):
    return cache / (problem + "-state.npz")


def pack_state(path, model, joined, bank_head, bank):
    params = {"bank": bank, "maps": model.system.switch.local}
    for name, h in [
        ("semantic", model.system.model),
        ("seed", model.system.anchor),
        ("ordinary", joined),
        ("head", bank_head),
    ] + [(f"tool{k}", layer) for k, layer in enumerate(model.tools)]:
        params[name + "_w"] = h.w
        params[name + "_b"] = h.bias
    atomic_npz(path, **params)


def unpack(path):
    with np.load(path, allow_pickle=False) as a:

        def layer(name):
            return Head(a[name + "_w"], a[name + "_b"])

        switch = Switch.learn(a["maps"])
        base = Reuse(layer("semantic"), layer("seed"), switch)
        tools = tuple(layer(f"tool{k}") for k in range(len(switch.local)))
        return Hybrid(base, tools), layer("ordinary"), layer("head"), a["bank"]


def develop(groups, cache, problem):
    initial, write, guard, tune = (groups[k] for k in TRAIN)
    placement = fit(groups)
    references = choose_references(groups)
    provisional = Hybrid.fit(initial, Batch.join(write, guard))
    routing = tune_policy(provisional, tune)
    forecasts, _ = compare(provisional, tune, routing)
    gold = tune.y.argmax(1)
    diagnostics = {k: int((v == gold).sum()) for k, v in forecasts.items()}
    final = Hybrid.fit(initial, Batch.join(write, guard, tune))
    all_data = Batch.join(initial, write, guard, tune)
    ordinary = linear(features(all_data), all_data.y)
    head, bank, _ = build(groups, placement)
    store = state_file(cache, problem)
    pack_state(store, final, ordinary, head, bank)
    return dict(
        state=digest(store),
        placement=placement,
        refs=references,
        routing=routing,
        pilot=diagnostics,
        default=final.system.switch.default.tolist(),
        table=final.system.switch.local.tolist(),
    )


def truth_digests(base, hold):
    """Bind only the answer record, after fitting. No text or hints enter selection."""
    matrix = targets(base.y)
    result = {}
    for problem in PROBLEMS:
        data = hashlib.sha256()
        for e in hold:
            value = e.label if problem == "native" else matrix[e.region, e.label]
            data.update(f"{e.source},{e.region},{value}\n".encode("ascii"))
        result[problem] = data.hexdigest()
    return result


def freeze(assets, cache, lock):
    if lock.exists() or any((cache / f"hold.{ext}").exists() for ext in ("json", "npz")):
        raise FileExistsError("Freeze only with fresh training inputs and no holdout data")
    if any(state_file(cache, p).exists() for p in PROBLEMS):
        raise FileExistsError("Use a new cache to fit again")
    _, parts = checked(assets)
    _, inputs = training(cache, parts)
    content = dict(source=sources(), inputs=bindings(cache), plans={})
    for problem in PROBLEMS:
        print("Fitting", problem, flush=True)
        row = develop(task(inputs, problem), cache, problem)
        print(problem, row["routing"]["selected"], row["pilot"], flush=True)
        content["plans"][problem] = row
    content["truth_sha256"] = truth_digests(inputs["base"], parts["hold"])
    if content["source"] != sources() or content["inputs"] != bindings(cache):
        raise RuntimeError("Source or training cache changed during fit")
    lock.parent.mkdir(parents=True, exist_ok=True)
    write_new(lock, content)
    print("Locked", digest(lock))


def check_lock(cache, lock):
    saved = json.loads(lock.read_bytes())
    if saved["source"] != sources() or saved["inputs"] != bindings(cache):
        raise ValueError("Frozen code, environment or training inputs have changed")
    for task_name in PROBLEMS:
        if saved["plans"][task_name]["state"] != digest(state_file(cache, task_name)):
            raise ValueError("Different fitted model")
    return saved


def score_problem(groups, plan, state):
    system, plain, bank_head, bank = state
    held = groups["hold"]
    guesses, flags = compare(system, held, plan["routing"])
    guesses["linear_pooled"] = plain(features(held)).argmax(1)
    recent = Batch.join(groups["write"], groups["guard"], groups["tune"])
    all_data = Batch.join(groups["base"], recent)
    for key, params in plan["refs"].items():
        t = recent if key.endswith("_recent") else all_data
        guesses[key] = refs(t, held, key, params["reg"]).argmax(1)
    guesses["nearest"] = neighborhood(all_data, held)
    bank_calls = None
    for name, conf in plan["placement"]["rules"].items():
        rule = Decision.parse(conf)
        values, calls = rule.compile(bank).run(
            bank_head(held.x), held.z, held.group, rule.threshold()
        )
        guesses["edit_" + name] = values.argmax(1)
        if name == "learned":
            bank_calls = calls
    flags["bank_call"] = bank_calls
    return guesses, flags


def export(path, rows):
    cols = list(rows)
    with path.open("x", newline="", encoding="utf8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(cols)
        out.writerows(zip(*[rows[k].tolist() for k in cols], strict=True))


def score(assets, cache, lock, output):
    info = check_lock(cache, lock)
    if output.exists():
        raise FileExistsError("Use a new result folder")
    _, parts = checked(assets)
    coords, data = training(cache, parts)
    if info["truth_sha256"] != truth_digests(data["base"], parts["hold"]):
        raise ValueError("Changed holdout row order or targets")
    data["hold"] = batch(parts["hold"], load(cache, "hold", parts["hold"]), coords)
    family = np.array([r.source for r in parts["hold"]])
    outputs = dict(lock=digest(lock), hold=digest(cache / "hold.npz"), tasks={})
    results = {}
    for problem in PROBLEMS:
        plan = info["plans"][problem]
        groups = task(data, problem)
        state = unpack(state_file(cache, problem))
        predictions, trace = score_problem(groups, plan, state)
        source = groups["hold"].group
        gold = groups["hold"].y.argmax(1)
        calls = {
            k: trace[k].astype(int)
            for k in ("ask", "random_call", "exception", "lookup", "bank_call")
        }
        metrics = compare_predictions(predictions, gold, family, source, calls)
        outputs["tasks"][problem] = metrics
        results[problem] = dict(
            family=family, locale=source, truth=gold, margin=trace["margin"], **calls, **predictions
        )
        print(problem, {k: v["correct"] for k, v in metrics["methods"].items()}, flush=True)
        print(
            "Calls",
            metrics["calls"],
            "Accuracy",
            metrics["accuracy_goal"],
            "Economy",
            metrics["economy_goal"],
            flush=True,
        )
    check_lock(cache, lock)
    output.mkdir(parents=True)
    for problem in PROBLEMS:
        path = output / f"{problem}.csv"
        export(path, results[problem])
        outputs["tasks"][problem]["sha256"] = digest(path)
    write_new(output / "summary.json", outputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("freeze", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/scope"))
    cli.add_argument("--lock", type=Path, default=Path("cache/scope/lock.json"))
    cli.add_argument("--out", type=Path, default=Path("runs/scope"))
    a = cli.parse_args()
    if a.task == "freeze":
        freeze(a.assets, a.cache, a.lock)
    else:
        score(a.assets, a.cache, a.lock, a.out)
