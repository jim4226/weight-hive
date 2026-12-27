"""Choose where to apply a single change on anonymous development requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from direct.run import Machine
from articles import features, study
from scope.study import write_new
from . import engine, gate, signals, source

CACHE = Path("cache/blind")
PROTOCOL = CACHE / "calibration.json"
WEIGHTS = f"w{engine.STEP}"
PERMUTATION = 510415


def source_policy():
    lock = study.DEV / "lock.json"
    return study.with_policy(lock, study.DEV / "policy.json")["model"]


def train(prefixes, outcomes):
    n = len(outcomes)
    if n != 32 or len(prefixes) != n or signals.COLUMNS + ("probe",) != gate.COLUMNS:
        raise ValueError("Need 32 calibration pairs and the same input order")
    loss = {k: np.concatenate([p[k][:, 0] for p in outcomes]) / engine.SCORED for k in outcomes[0]}
    group = np.repeat(np.arange(n), 4)
    learned = {}
    for name, key in (("weights", WEIGHTS), ("text", "text")):
        x = np.concatenate([p[name] for p in prefixes])
        learned[name] = gate.fit(x, loss["leave"] - loss[key], group)
    scores = {k: float(v.mean()) for k, v in loss.items()}
    candidates = ["leave", *(f"w{s}" for s in engine.SCALES)]
    tuned = min(candidates, key=scores.get)
    keep = ("chosen", "fixed", "cv", "grid", "penalties", "diagnostics")
    return learned, dict(
        pairs=n,
        rows=n * 4,
        scores=scores,
        tuned=tuned,
        decisions={k: {j: v[j] for j in keep} for k, v in learned.items()},
    )


def calibrate(args):
    if PROTOCOL.exists() or (CACHE / "model.json").exists() or (CACHE / "evaluation").exists():
        raise FileExistsError("Use a fresh working directory")
    runtime = Machine(args.assets, args.device, study.pacer(args))
    vocab = features.Vocabulary(runtime)
    memory = source_policy()
    pairs, _ = source.select(runtime.tokenizer)
    prefixes, outcomes = [], []
    rng = np.random.default_rng(PERMUTATION)
    for i, pair in enumerate(pairs):
        support, query, _ = engine.anonymize(pair, rng)
        tool = engine.enroll(runtime, vocab, support)
        runtime.pace()
        prefixes.append(engine.preview(runtime, vocab, tool, query[:, :32].copy()))
        outcomes.append(engine.alternatives(runtime, vocab, tool, query, memory))
        runtime.restored()
        runtime.pace()
        print("Development pair", i + 1, "of", len(pairs), flush=True)
    learned, details = train(prefixes, outcomes)
    CACHE.mkdir(exist_ok=True, parents=True)
    write_new(CACHE / "model.json", learned)
    write_new(PROTOCOL, details)
    print(json.dumps(details["scores"]))
    print("Best constant", details["tuned"], flush=True)
    for key, val in learned.items():
        print(key, val["fixed"], val["chosen"], val["cv"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, default=Path("assets"))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--thermal", action="store_true")
    calibrate(ap.parse_args())
