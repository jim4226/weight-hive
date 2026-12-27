"""Freeze the development decisions and evaluate disjoint interrupted articles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from direct.run import Machine
from hive.intent_data import REVISION, digest
from scope.study import write_new
from . import decisions, features, fit, outcome, signal, source

HERE = Path(__file__).resolve().parent
CODE = (
    "source.py",
    "design.md",
    "source.md",
    "protocol.md",
    "features.py",
    "adapt.py",
    "calibrate.py",
    "extend.py",
    "signal.py",
    "decisions.py",
    "fit.py",
    "outcome.py",
    "study.py",
    "physical.py",
)
CACHE = Path("cache/articles")
PUBLIC = Path("results/articles")
DEV = CACHE / "final"
TAGS = ("leave", "local_center_0.01", "shared_center_0.003")


def stamp():
    return dict(
        revision=REVISION,
        data=source.ARCHIVE_SHA,
        source_seed=source.SEED,
        files={k: digest(HERE / k) for k in CODE},
        features=list(signal.COLUMNS),
        calibration=source.CALIBRATION,
        evaluation=source.EVALUATION,
        group_size=4,
    )


def verify_lock(path):
    plan = json.loads(path.read_bytes())
    if (
        plan["inputs"] != stamp()
        or plan["long_update"] != 0.003
        or plan["long_cache"] != 0.01
        or plan["settings"] != list(TAGS)
        or plan["dev_rows"] != 12_288
    ):
        raise ValueError("The frozen decision inputs changed")
    return plan


def temperature(index):
    output = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    value = float(output.stdout.strip())
    if not 0 < value < 130:
        raise RuntimeError("Missing temperature information")
    return value


def pacer(args):
    if not 0 <= args.pause <= 60:
        raise ValueError("Use a delay between zero and 60 seconds")
    if args.thermal and args.device != "cuda":
        raise ValueError("The thermal check requires CUDA and nvidia-smi")

    def pause():
        if args.device == "cuda":
            torch.cuda.synchronize()
        time.sleep(args.pause)
        if args.thermal:
            # Only read a sensor. Never change clock, fan or device settings.
            index = torch.cuda.current_device()
            for _ in range(30):
                if temperature(index) < 76:
                    break
                time.sleep(2)
            else:
                raise RuntimeError("GPU remains warm. Resume later using the same lock.")

    return pause


def freeze(args):
    target = args.freeze_to
    if target.exists() or args.shards.exists() or args.out.exists():
        raise FileExistsError("Freeze once before scoring")
    raw = json.loads((CACHE / "dev.json").read_bytes())
    long = json.loads((DEV / "retained.json").read_bytes())
    if raw["eligible"] != long["eligible"] or raw["groups"] != 16:
        raise ValueError("Different development sample")
    scores = raw["means"]
    expected = (
        "local_center_0.01",
        "shared_center_0.003",
        "cache_32.0_0.1",
        "mix_center_0.003_32.0_0.1",
    )
    for key in expected:
        family = key.split("_")[0] + "_"
        if min((k for k in scores if k.startswith(family)), key=scores.get) != key:
            raise ValueError("A development optimum has changed")
    extra = long["scores"]
    for key in ("update_0.003", "memory_0.01"):
        tag = key.split("_")[0] + "_"
        if min((k for k in extra if k.startswith(tag)), key=extra.get) != key:
            raise ValueError("Full-context repeat changed the choice")
    with np.load(DEV / "routers.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    if arrays["x"].shape != (12288, len(signal.COLUMNS)) or not np.array_equal(
        arrays["groups"], np.repeat(np.arange(16), 768)
    ):
        raise ValueError("Wrong number of development articles")
    for tag, key in zip(TAGS, ("short", "call", "write"), strict=True):
        if abs(arrays[key].mean() - scores[tag]) > 2e-6:
            raise ValueError("Calibration trajectories disagree")
    model = fit.fit(**arrays)
    target.parent.mkdir(parents=True, exist_ok=True)
    policy = target.with_name("policy.json")
    write_new(policy, model)
    proposal = dict(
        inputs=stamp(),
        regression_input=digest(DEV / "routers.npz"),
        dev_rows=len(arrays["x"]),
        eligible=raw["eligible"],
        grid=raw["means"],
        long_grid=extra,
        settings=list(TAGS),
        long_update=0.003,
        long_cache=0.01,
        policy_sha=digest(policy),
        cv=model["cv"],
        diagnostics=model["diagnostics"],
        penalties={k: model[k]["penalty"] for k in ("action", "gate")},
    )
    write_new(target, proposal)
    verify_lock(target)
    print("Recorded", digest(target), "on", proposal["dev_rows"], "development tokens")
    print("CV", model["cv"], flush=True)


def with_policy(path, policy):
    plan = verify_lock(path)
    if digest(policy) != plan["policy_sha"]:
        raise ValueError("Selector changed since calibration")
    model = json.loads(policy.read_bytes())
    if (
        plan["cv"] != model["cv"]
        or plan["diagnostics"] != model["diagnostics"]
        or plan["penalties"] != {k: model[k]["penalty"] for k in ("action", "gate")}
    ):
        raise ValueError("Selector and calibration summary disagree")
    return {**plan, "model": model}


def stored(folder, index, signature):
    item = json.loads((folder / f"{index:03}.json").read_bytes())
    if item["lock"] != signature or item["index"] != index:
        raise ValueError("Shard belongs to another study")
    return item


def record(args):
    if args.out.exists():
        raise FileExistsError("Use a fresh output folder")
    plan = with_policy(args.lock, args.policy)
    signature = digest(args.lock)
    args.shards.mkdir(exist_ok=True, parents=True)
    engine = Machine(args.assets, args.device, pacer(args))
    vocab = features.Vocabulary(engine)
    _, test, count = source.select(engine.tokenizer)
    if count != plan["eligible"] or len(test) != 384 or len(vocab.ids) != 151665:
        raise ValueError("Source or model mismatch")
    total = len(test) // 4
    clock = time.perf_counter()
    rows = []
    for i in range(total):
        path = args.shards / f"{i:03}.json"
        if not path.exists():
            with torch.inference_mode():
                result = decisions.analyze(test[4 * i : 4 * i + 4], engine, vocab, plan)
                engine.restored()
            entry = dict(
                lock=signature,
                index=i,
                device=args.device,
                torch=str(torch.__version__),
                record=result,
            )
            # Write a complete shard before exposing it to a resumed run.
            part = path.with_suffix(".part")
            write_new(part, entry)
            part.rename(path)
        item = stored(args.shards, i, signature)
        if item["device"] != args.device or item["torch"] != str(torch.__version__):
            raise ValueError("Use the same runtime for every group")
        rows.append(item["record"])
        print(
            "Completed group",
            i + 1,
            "of",
            total,
            "elapsed",
            round(time.perf_counter() - clock, 1),
            flush=True,
        )
    verify_lock(args.lock)
    if digest(args.lock) != signature or engine.restored() is not True:
        raise ValueError("Recipe or original model changed")
    result = outcome.report(rows)
    result.update(
        lock=signature,
        device=args.device,
        torch=str(torch.__version__),
        vocabulary=len(vocab.ids),
        records=rows,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_new(args.out, result)
    print("Final", digest(args.out), flush=True)
    for key, stats in result["methods"].items():
        print(key, round(stats["nats"], 6), stats["correct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--freeze-to", type=Path, default=DEV / "lock.json")
    p.add_argument("--lock", type=Path, default=PUBLIC / "lock.json")
    p.add_argument("--policy", type=Path, default=DEV / "policy.json")
    p.add_argument("--out", type=Path, default=Path("runs/articles/summary.json"))
    p.add_argument("--shards", type=Path, default=CACHE / "evaluation")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--pause", type=float, default=0.0)
    p.add_argument("--thermal", action="store_true", help="pause on a warm NVIDIA sensor")
    opts = p.parse_args()
    (freeze if opts.stage == "freeze" else record)(opts)
