"""Pair attention-state reuse and raw replay on the original four anonymous pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from articles import features, study as earlier
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from . import live, reuse, source, study

FILES = ("blind/reuse.py", "blind/reuse.md", "blind/speed.py")
BASE = study.PUBLIC.parent
LOCAL = study.CACHE / "reuse_lock.json"
DEST = study.DUMP / "reuse.json"


def protocol(lock):
    return dict(
        files={f: digest(study.ROOT / f) for f in FILES},
        old_lock=digest(study.PUBLIC),
        timing=digest(BASE / "timing.json"),
        local=digest(lock),
        rounds=3,
        pairs=4,
        seed=live.SEED,
    )


def run(args):
    if DEST.exists():
        raise FileExistsError(DEST)
    spec = protocol(args.lock)
    model = study.check(json.loads(args.lock.read_bytes()))
    if args.stage == "freeze":
        write_new(LOCAL, spec)
        print("Frozen", digest(LOCAL))
        return
    if json.loads(args.plan.read_bytes()) != spec:
        raise ValueError("Inputs differ from the locked protocol")
    mark = digest(args.plan)
    runtime = Machine(args.assets, args.device, earlier.pacer(args))
    vocab = features.Vocabulary(runtime)
    _, pairs = source.select(runtime.tokenizer)
    if len(pairs) != 77 or len(vocab.ids) != 151665:
        raise ValueError("Unexpected number of articles or vocabulary size")
    bench = reuse.benchmark(runtime, vocab, pairs[: spec["pairs"]], model, rounds=spec["rounds"])
    study.check(json.loads(args.lock.read_bytes()))
    if spec != protocol(args.lock) or digest(args.plan) != mark or runtime.restored() is not True:
        raise RuntimeError("Model or protocol changed during the run")
    study.DUMP.mkdir(parents=True, exist_ok=True)
    write_new(DEST, dict(lock=mark, benchmark=bench, restored=True))
    print(DEST, digest(DEST), bench["checks"])
    for name, data in bench["methods"].items():
        print(name, data["p50_ns"] / 1e6, "ms", data["correct"], "correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--lock", type=Path, default=study.PUBLIC)
    parser.add_argument("--plan", type=Path, default=BASE / "reuse_lock.json")
    run(parser.parse_args())
