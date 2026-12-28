"""Public protocol, ungraded runs and verification for one-word extraction."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from direct.run import atomic_npz
from prospect import capture, large, pace, scale, tasks
from prospect.decide import Voter

from . import data, engine
from .model import Learner, Readout, Rows, capture_one, physical

VERSION = "WH-fieldtest-1"
SRC = Path("fieldtest")
PUBLIC = Path("results/fieldtest")
OUT = Path("runs/fieldtest")
LOCK = PUBLIC / "protocol.json"
SEAL = PUBLIC / "commitment.json"
MODELS = ("qwen", "large")


def write_once(path, buf):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        if path.read_bytes() == buf:
            return
        raise ValueError(f"Existing record differs: {path}")
    with TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / "partial"
        tmp.write_bytes(buf)
        tmp.rename(path)


def protocol():
    sources = sorted([*SRC.glob("*.py"), SRC / "plan.md", SRC / "inputs.json"])
    if len(sources) < 9:
        raise ValueError("Missing study files")
    return tasks.serialize(
        {
            "version": VERSION,
            "upstream": large.check(),
            "files": {p.as_posix(): capture.sha(p) for p in sources},
        }
    )


def check():
    if LOCK.read_bytes() != protocol():
        raise ValueError("Study protocol changed")
    return capture.sha(LOCK)


def features(model, machine, stamp, turns, practice):
    train, tests = {}, {}
    for d in range(16):
        p = data.CACHE / model / f"domain-{d}.npz"
        key = tasks.hashed([stamp, d, model])
        if not p.exists():
            arrays = capture_one(machine, turns[d], practice[d])
            atomic_npz(p, **arrays, fingerprint=key)
        with np.load(p, allow_pickle=False) as f:
            if f["fingerprint"].item() != key:
                raise ValueError("Features were collected with another protocol")
            train[d] = Rows(f["z"], f["r"])
            tests[d] = Rows(f["test_z"], f["test_r"])
        for a, n in ((train[d], (48,)), (tests[d], (4, 32))):
            for block, width in zip((a.r, a.z), machine.weight.shape, strict=True):
                if block.shape != (*n, width) or not np.isfinite(block).all():
                    raise ValueError("Invalid features")
        print("Encoded", model, d + 1, flush=True)
    return train, tests


def held_ids(fold):
    return [d for d in range(16) if d % 4 == fold]


def pair(output, test, state, examples=False):
    """Compare the two phrasings, keeping the matrix fixed."""
    return [
        output.predict(test[k], state).tolist()
        for k in ((2, 3) if examples else (0, 1))
    ]


def forecast(history, fold, order, tests, output, frozen):
    # No evaluation responses are available to the rollout code.
    held = held_ids(fold)
    checkpoint = []
    for step in engine.CHECKS:
        state = history.states[step]
        if state is history.states[0]:
            batch = [frozen[d] for d in held]
        else:
            batch = [pair(output, tests[d], state) for d in held]
        checkpoint.append(batch)
    end = []
    for d in order:
        state = history.bank.get(d, history.states[-1])
        if state is history.states[0]:
            end.append(frozen[d])
        else:
            end.append(pair(output, tests[d], state))
    return {
        "new": np.transpose(checkpoint, (2, 0, 1, 3)).tolist(),
        "end": np.transpose(end, (1, 0, 2)).tolist(),
        "trace": history.trace,
    }


def reference(order, fold, frozen, demos=None):
    first = np.transpose([frozen[d] for d in held_ids(fold)], (1, 0, 2))
    end = [
        demos[d] if demos is not None and d in order[-4:] else frozen[d] for d in order
    ]
    return {
        "new": np.repeat(first[:, None], len(engine.CHECKS), axis=1).tolist(),
        "end": np.transpose(end, (1, 0, 2)).tolist(),
        "trace": [],
    }


def source(model, fold, seed):
    return OUT / model / f"run-{fold}-{seed}.json"


def predict(model, assets):
    stamp = check()
    turns = data.load("inputs")
    labels = np.asarray(data.load("practice"), dtype=np.int64)
    if len(turns) != 16 or labels.shape != (16, 48):
        raise ValueError("Unexpected practice dimensions")
    start = time.monotonic()
    loader = scale.start if model == "large" else capture.start
    m = loader(assets, "cuda")
    pace.throttle(m)
    with m.torch.inference_mode():
        train, tests = features(model, m, stamp, turns, labels)
        output = Readout(m)
        y = dict(enumerate(labels))
        live = physical(m, output, train, y, turns)
        print("Installed", model, live, flush=True)
        voter = Voter(m)
        initial = engine.empty(*m.weight.shape)
        frozen = {d: pair(output, tests[d], initial) for d in train}
        demos = {d: pair(output, tests[d], initial, True) for d in train}
        for i, (fold, seed, order) in enumerate(engine.schedules()):
            target = source(model, fold, seed)
            if target.exists():
                load_prediction(model, stamp, fold, seed, order, live)
                continue
            learner = Learner(
                output, voter, {d: train[d] for d in order}, {d: y[d] for d in order}
            )
            policies = {
                "base": reference(order, fold, frozen),
                "examples": reference(order, fold, frozen, demos),
            }
            for policy in engine.ARMS:
                if policy in policies:
                    continue
                h = engine.play(learner, policy, fold, seed, order)
                policies[policy] = forecast(h, fold, order, tests, output, frozen)
                m.restored()
            result = {
                "protocol": stamp,
                "model": model,
                "fold": fold,
                "seed": seed,
                "order": order,
                "physical": live,
                "policies": policies,
            }
            write_once(target, tasks.serialize(result))
            print(model, i + 1, "of 16", round(time.monotonic() - start, 1), flush=True)


def load_prediction(model, stamp, fold, seed, order, live=None):
    raw = source(model, fold, seed).read_bytes()
    record = json.loads(raw)
    expected = {
        "model": model,
        "protocol": stamp,
        "fold": fold,
        "seed": seed,
        "order": order,
    }
    if tasks.serialize(record) != raw or any(
        record[k] != v for k, v in expected.items()
    ):
        raise ValueError("Changed schedule or record")
    if live is not None and live != record["physical"]:
        raise ValueError("Physical check differs")
    if set(record["policies"]) != set(engine.ARMS):
        raise ValueError("Missing treatment")
    for key, arm in record["policies"].items():
        expected_steps = 0 if key in ("base", "examples") else len(order)
        if len(arm["trace"]) != expected_steps:
            raise ValueError("Wrong number of decisions")
        for k, shape in (("new", (2, 5, 4, 32)), ("end", (2, 12, 32))):
            arr = np.asarray(arm[k])
            if (
                arr.shape != shape
                or arr.dtype.kind != "i"
                or arr.min() < 0
                or arr.max() >= 151936
            ):
                raise ValueError("Malformed predictions")
    return record


def commitment():
    stamp = check()
    runs = {}
    for model in MODELS:
        checks = None
        runs[model] = []
        for fold, seed, order in engine.schedules():
            r = load_prediction(model, stamp, fold, seed, order, checks)
            checks = r["physical"]
            runs[model].append(tasks.hashed(r))
    return tasks.serialize({"version": VERSION, "protocol": stamp, "runs": runs})


def require_seal():
    if not SEAL.is_file() or commitment() != SEAL.read_bytes():
        raise ValueError("Check both models before reading final labels")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=("register", "predict", "seal", "verify"))
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    args = cli.parse_args()
    if args.op == "register":
        write_once(LOCK, protocol())
        print("Protocol", check())
    elif args.op == "predict":
        if args.model is None:
            cli.error("--model is required")
        predict(args.model, args.assets)
    elif args.op == "seal":
        write_once(SEAL, commitment())
        print("Predictions", capture.sha(SEAL))
    else:
        require_seal()
        print("Verified both checkpoints under", check())


if __name__ == "__main__":
    main()
