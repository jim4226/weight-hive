"""Lock the anonymous control choices, then score unseen article pairs."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from articles import features, study as earlier
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from . import calibrate, engine, gate, outcome, source

ROOT = Path(__file__).resolve().parents[1]
CACHE = calibrate.CACHE
MODEL = CACHE / "model.json"
PUBLIC = ROOT / "results/blind/lock.json"
OLD = ROOT / "results/articles/lock.json"
DUMP = Path("runs/blind")
ORDER = 510416
FILES = (
    "blind/source.md",
    "blind/design.md",
    "blind/source.py",
    "blind/signals.py",
    "blind/engine.py",
    "blind/gate.py",
    "blind/calibrate.py",
    "blind/study.py",
    "blind/outcome.py",
    "blind/live.py",
    "blind/timing.md",
)


def fingerprint():
    return dict(
        files={k: digest(ROOT / k) for k in FILES},
        enrollment=256,
        visible=engine.VISIBLE,
        targets=engine.SCORED,
        step=engine.STEP,
        order=ORDER,
        prior=source.PRIOR_SHA,
        prior_fit=digest(earlier.DEV / "lock.json"),
        evaluation=source.EVAL_SHA,
        seed=outcome.SEED,
        draws=outcome.DRAWS,
    )


def check(plan):
    earlier.verify_lock(OLD)
    if plan["inputs"] != fingerprint() or plan["old_lock"] != digest(OLD):
        raise ValueError("Recorded procedure changed")
    if plan["model_sha"] != digest(MODEL):
        raise ValueError("A fitted rule changed")
    model = json.loads(MODEL.read_bytes())
    data = plan["calibration"]
    if (
        data["rows"] != 128
        or data["pairs"] != 32
        or data != json.loads(calibrate.PROTOCOL.read_bytes())
    ):
        raise ValueError("Wrong calibration data")
    for k in ("weights", "text"):
        if data["decisions"][k] != {j: model[k][j] for j in data["decisions"][k]}:
            raise ValueError("Calibration summaries disagree")
    return model


def freeze():
    if (CACHE / "evaluation").exists() or DUMP.exists():
        raise FileExistsError("Freeze before making experimental observations")
    local = CACHE / "lock.json"
    cal = json.loads(calibrate.PROTOCOL.read_bytes())
    d = dict(inputs=fingerprint(), calibration=cal, model_sha=digest(MODEL), old_lock=digest(OLD))
    check(d)
    write_new(local, d)
    print("Frozen", digest(local), cal["tuned"], cal["decisions"]["weights"]["chosen"])


def one(runtime, vocab, pair, rng, model, memory):
    support, queries, owner = engine.anonymize(pair, rng)
    tool = engine.enroll(runtime, vocab, support)
    runtime.pace()
    # Copy so the visible views cannot expose later tokens through their backing object.
    prefixes = queries[:, : engine.VISIBLE].copy()
    inputs = engine.preview(runtime, vocab, tool, prefixes)
    votes = {k: gate.predict(model[k], v) for k, v in inputs.items()}
    # Only now pass the full requests to the scorer.
    scores = engine.alternatives(runtime, vocab, tool, queries, memory)
    runtime.restored()
    runtime.pace()
    return outcome.public_record(owner, votes, scores), tool.bytes_used()


def run(args):
    flag = args.stage == "timing"
    destination = DUMP / ("timing.json" if flag else "summary.json")
    if destination.exists():
        raise FileExistsError(destination)
    plan = json.loads(args.lock.read_bytes())
    model = check(plan)
    mark = digest(args.lock)
    runtime = Machine(args.assets, args.device, earlier.pacer(args))
    vocab = features.Vocabulary(runtime)
    _, pairs = source.select(runtime.tokenizer)
    if len(vocab.ids) != 151665 or len(pairs) != 77:
        raise ValueError("Unexpected vocabulary or number of pairs")
    meta = dict(lock=mark, device=args.device, torch=str(torch.__version__))
    if flag:
        from .live import benchmark

        results = benchmark(runtime, vocab, pairs[:4], model, rounds=3)
        data = dict(**meta, benchmark=results)
    else:
        rng = np.random.default_rng(ORDER)
        memory = calibrate.source_policy()
        # An exact digest depends on the runtime used to fit the small two-stage
        # cache. Bind scoring to its own earlier, locally locked calibration.
        if digest(earlier.DEV / "lock.json") != plan["inputs"]["prior_fit"]:
            raise ValueError("Changed earlier calibration")
        records = []
        sizes = []
        shards = CACHE / "evaluation"
        shards.mkdir(exist_ok=True, parents=True)
        start = time.perf_counter()
        for i, pair in enumerate(pairs):
            path = shards / f"{i:03}.json"
            if not path.exists():
                rows, size = one(runtime, vocab, pair, rng, model, memory)
                temp = path.with_suffix(".part")
                write_new(temp, dict(**meta, index=i, rows=rows, storage=size))
                temp.rename(path)
            else:
                rng.permutation(4)
            item = json.loads(path.read_bytes())
            if item["index"] != i or any(item[k] != v for k, v in meta.items()):
                raise ValueError("Shard belongs to a different run")
            records.append(item["rows"])
            sizes.append(item["storage"])
            print(
                "Pair",
                i + 1,
                "of",
                len(pairs),
                "elapsed",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        data = outcome.report(records, plan["calibration"])
        data.update(**meta, records=records, storage=sizes)
        print("Primary comparison", data["comparisons"]["chosen_over_fixed"], flush=True)
    check(plan)
    if digest(args.lock) != mark or runtime.restored() is not True:
        raise ValueError("Model or procedure changed during the experiment")
    DUMP.mkdir(parents=True, exist_ok=True)
    write_new(destination, data)
    print(destination, digest(destination), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score", "timing"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pause", type=float, default=0)
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--lock", type=Path, default=PUBLIC)
    opts = parser.parse_args()
    if opts.stage == "freeze":
        freeze()
    else:
        run(opts)
