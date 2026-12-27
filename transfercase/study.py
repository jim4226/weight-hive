"""Choose and lock decisions on HINT3 training data, then score an independent capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hive.intent_data import REVISION, digest
from .capture import binding, checked_test, read_features
from .data import BOTS, CACHE, REVISION as DATA_REVISION, heldout, train
from .metrics import report
from .policy import fit, stages


def code_hash():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in (
        "transfercase/data.py", "transfercase/policy.py", "transfercase/capture.py",
        "transfercase/metrics.py", "transfercase/study.py", "transfercase/protocol.md",
        "direct/run.py", "hive/extract.py", "hive/intent_data.py", "hive/online_data.py",
        "routing/collect.py", "routing/policy.py",
    ):
        h.update((root / file).read_text(encoding="utf8").encode())
    return h.hexdigest()


def fingerprint(model):
    h = hashlib.sha256()
    for obj in (model, *model.updates):
        for key, array in vars(obj).items():
            if isinstance(array, np.ndarray):
                h.update(key.encode())
                h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def header(cache):
    return dict(code=code_hash(), data=DATA_REVISION, model=REVISION, numpy=np.__version__,
                features=digest(cache / "train.npy"))


def check_lock(cache):
    path = cache / "lock.json"
    if not path.exists():
        raise FileNotFoundError("Freeze the training-only policy before requesting test data")
    lock = json.loads(path.read_bytes())
    if lock["source"] != header(cache):
        raise ValueError("Code, protocol, environment or training features changed")
    return lock


def develop(cache):
    rows = train(cache)
    labels = sorted({r.label for r in rows})
    ids = {label: i for i, label in enumerate(labels)}
    owner = np.array([k for k, _ in labels])
    y = np.array([ids[r.label] for r in rows])
    vectors = read_features(cache / "train.npy", len(rows))
    model, choice, grid = fit(vectors, y, owner)
    base, write, pilot = stages(y)
    sizes = {
        name: [int((part & (owner[y] == k)).sum()) for k in range(len(BOTS))]
        for name, part in (("base", base), ("write", write), ("pilot", pilot))
    }
    answers = model.predict(vectors[pilot], choice)
    inputs = binding(cache / "train.npy", [r.text for r in rows])
    meta = cache / "train-capture.json"
    if meta.exists() and json.loads(meta.read_bytes())["source"] != inputs:
        raise ValueError("Training feature file or request order changed")
    lock = dict(source=header(cache), training_order=inputs["inputs"], fitted=fingerprint(model), counts=sizes,
                selected=choice, grid=grid, pilot=report(answers, y[pilot], owner))
    return model, ids, owner, lock


def write_new(path, result):
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)


def freeze(cache):
    if (cache / "test.npy").exists():
        raise FileExistsError("Cannot freeze a new decision over existing test features")
    _, _, _, lock = develop(cache)
    write_new(cache / "lock.json", lock)
    return lock


def score(cache):
    expected = check_lock(cache)
    model, ids, owner, lock = develop(cache)
    if expected != lock:
        raise ValueError("The training fit or a selected decision changed after locking")
    rows = heldout(cache)
    vectors = checked_test(cache, rows)
    answers = model.predict(vectors, lock["selected"])
    if fingerprint(model) != lock["fitted"]:
        raise ValueError("Prediction modified the classifier")
    # No incoming label or business ID enters prediction.
    truth = np.array([ids[r.label] for r in rows])
    result = report(answers, truth, owner, intervals=True)
    result.update(lock=digest(cache / "lock.json"), features=digest(cache / "test.npy"))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pilot", "freeze", "score"))
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if (args.mode == "score") != (args.out is not None):
        cli.error("Provide --out for scoring only")
    if args.mode == "score":
        result = score(args.cache)
        write_new(args.out, result)
        print(json.dumps(result, indent=2))
    else:
        lock = freeze(args.cache) if args.mode == "freeze" else develop(args.cache)[-1]
        print(json.dumps({k: lock[k] for k in ("counts", "selected", "grid")}, indent=2))


if __name__ == "__main__":
    main()
