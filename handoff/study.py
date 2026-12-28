"""Calibrate a session fallback or replay on the previously inspected judgments."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import examples, engine, outcome

ROOT = examples.ROOT
CACHE = Path("cache/handoff")
RESULT = Path("runs/handoff/summary.json")
LOCK = ROOT / "results/handoff/lock.json"
FILES = ("design.md", "policy.py", "outcome.py", "engine.py", "study.py", "examples.py")


def signature():
    if engine.METHODS != outcome.METHODS or engine.BANDS != outcome.BANDS:
        raise RuntimeError("Changed method list")
    return dict(
        files={f: sha256((ROOT / "handoff" / f).read_bytes()).hexdigest() for f in FILES},
        source={
            k: sha256((examples.PRIOR / k).read_bytes()).hexdigest()
            for k in ("summary.json", "lock.json")
        },
        reused=True,
        rate=list(engine.STRENGTHS),
        weight=list(engine.MIXES),
        methods=list(engine.METHODS),
        stages=list(engine.BANDS),
        feedback=engine.FEEDBACK,
        min_share=engine.LIMIT,
        length=engine.LENGTH,
        groups=engine.COHORTS,
        tune_seed=engine.CAL_SEED,
        score_seed=engine.TEST_SEED,
        interval_seed=outcome.SEED,
        draws=outcome.DRAWS,
    )


def write(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    with path.open("xb") as f:
        f.write(content)
    print(path, sha256(content).hexdigest(), flush=True)


def freeze():
    if RESULT.exists():
        raise FileExistsError("Register the test before running it")
    plan = signature()
    validation = engine.tune(examples.read("tune"))
    if plan != signature():
        raise ValueError("Source changed")
    write(CACHE / "lock.json", dict(inputs=plan, selection=validation))
    print(validation, flush=True)


def score():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    recipe = LOCK.read_bytes()
    reg = json.loads(recipe)
    if reg["inputs"] != signature():
        raise ValueError("Changed inputs")
    sample = examples.read("test")
    raw = {k: [] for k in engine.FEEDBACK}
    for i, order in enumerate(engine.orders(sample.readers, engine.TEST_SEED)):
        for name, period in engine.FEEDBACK.items():
            record = engine.score_one(order, sample, reg["selection"], period)
            raw[name].append(record)
        print(i + 1, "/", engine.COHORTS, "groups", flush=True)
    report = outcome.report(raw)
    prior = json.loads((examples.PRIOR / "summary.json").read_bytes())
    for name in engine.FEEDBACK:
        rows = report[name]["all"]
        if rows["n"] != 32710:
            raise ValueError("Judgments lost")
        for m, source in (("shared", "blind"), ("call", "all")):
            a = rows["right"][m]
            b = prior["methods"][source]
            if a["hits"] != b["correct"] or abs(a["loss"] - b["loss"]) > 1e-9:
                raise ValueError("Failed to reproduce the complete-reader comparison")
    if recipe != LOCK.read_bytes() or reg["inputs"] != signature():
        raise RuntimeError("Changed during run")
    write(RESULT, dict(lock=sha256(recipe).hexdigest(), groups=raw, summary=report))
    print(report["every"]["tests"]["guard_over_static"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    (freeze if cli.parse_args().stage == "freeze" else score)()
