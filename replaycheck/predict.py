"""Sealable prediction archive. No evaluation labels are loaded by this module."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from direct.run import atomic_npz
from prospect import decide, edit
from . import capture, design as d, lock, play, sources


def fingerprint(model):
    files = ("replaycheck/play.py", "replaycheck/predict.py")
    return d.hashcode(lock.verify(), model, [d.digest(f) for f in files])


def path(model, index):
    return d.ROOT / model / f"history-{index:03d}.npz"


def header(model, k, stamp):
    return d.hashcode(stamp, model, k)


def load(model, k, stamp):
    with np.load(path(model, k), allow_pickle=False) as file:
        if str(file["stamp"]) != header(model, k, stamp):
            raise ValueError("Stale prediction archive")
        r = {a: file[a] for a in ("rows", "shadows", "answers")}
    if (
        r["rows"].shape != (3, d.N, 10)
        or r["shadows"].shape != (d.N, 6)
        or r["answers"].shape != (3, 2, d.N, 2, d.FAMILIES, d.TEST // 8)
        or any(a.dtype != np.uint8 for a in r.values())
    ):
        raise ValueError("Malformed predictions")
    return r


def bank(model, machine):
    x, queries = {}, []
    for i in range(d.FAMILIES):
        a = edit.convert(capture.read(model, i, machine))
        x[i] = edit.Views(a.x[:, :48].copy(), a.score[:, :48].copy())
        queries.append(edit.Views(a.x[:, 48:].copy(), a.score[:, 48:].copy()))
    q = [
        (np.vstack([a.x[j] for a in queries]), np.concatenate([a.score[j] for a in queries]))
        for j in (0, 1)
    ]
    return x, q


def predict(history, q):
    """At each arrival read parent and proposed patch, both labelings, all keys."""
    weights = np.stack([v for step in history for v in (step.before, step.candidate)])
    out = []
    for j, (x, scores) in enumerate(q):
        pred = ((weights @ x.T + scores) > 0).astype("uint8") ^ j
        out.append(np.packbits(pred.reshape(d.N, 2, d.FAMILIES, d.TEST), axis=-1))
    return np.stack(out)


def rollout(spec, x, y, q, voter, limit, rate):
    fold, seed, j, _, order = spec
    access = {i: x[i] for i in order}
    labels = {i: y[i] for i in order}
    histories = [
        play.run(arm, fold, seed, order, j, access, labels, voter, limit, rate) for arm in d.ARMS
    ]
    return dict(
        rows=np.array([[r.row[:10] for r in h] for h in histories], dtype="uint8"),
        shadows=np.array([r.row[10:] for r in histories[0]], dtype="uint8"),
        answers=np.stack([predict(h, q) for h in histories]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=d.MODELS)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    m = args.model
    stamp = fingerprint(m)
    rate = json.loads(d.CAL.read_bytes())[m]["coin"]
    y = np.asarray(sources.source("practice"), dtype="uint8")
    machine = capture.load_machine(m, args.assets)
    voter = decide.Voter(machine)
    limit = 0.02 * float(machine.weight.double().norm()) / np.linalg.norm(voter.axis)
    x, q = bank(m, machine)
    begin = time.monotonic()
    with machine.torch.inference_mode():
        for k, spec in enumerate(d.runs()):
            dest = path(m, k)
            if not dest.exists():
                r = rollout(spec, x, y, q, voter, float(limit), rate)
                machine.restored()
                atomic_npz(dest, **r, stamp=header(m, k, stamp))
            load(m, k, stamp)
            if k % 5 == 0 or k == 2 * d.FAMILIES * d.ORDERS - 1:
                print(
                    m,
                    k + 1,
                    "elapsed",
                    round(time.monotonic() - begin, 2),
                    voter.features.cache_info(),
                    flush=True,
                )
    machine.restored()
    print("Peak GPU MB", round(machine.torch.cuda.max_memory_allocated() / 1e6))


if __name__ == "__main__":
    main()
