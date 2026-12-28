"""Calibrate the random veto with the OLD 55-task histories only. No test scores."""

import argparse
import json

import numpy as np

from prospect import plan, tasks, stream, edit
from .design import CAL, MODELS, ROOT, data, priority, samples, KEEP, FORK, SHARE


def registry(model):
    if model == "large":
        from prospect import scale as loader
    elif model == "smol":
        from prospect import second as loader
    else:
        from prospect import capture as loader
    return loader


def fit(model):
    loader = registry(model)
    logs = json.loads((plan.PUBLIC / (model + "-probes.json")).read_bytes())["runs"]
    y = {i: np.array(v) for i, v in enumerate(tasks.load("practice"))}
    x = {}
    for i in plan.STUDY:
        raw = loader.read(i)
        f = edit.convert(raw)
        x[i] = edit.Views(f.x[:, :48].copy(), f.score[:, :48].copy())
    with np.load(ROOT.parent / "prospect" / "predictions" / model / "0.npz") as control:
        cap = .02 * float(control["norm"]) / np.linalg.norm(edit.axis(raw["d"]))
    num, den, ordinary = 0, 0, 0
    for (fold, seed, j, _, order), history in zip(plan.runs(), logs, strict=True):
        u = np.zeros(x[order[0]].x.shape[-1])
        clones = {}
        for t, (i, row) in enumerate(zip(order, history["decisions"][1], strict=True)):
            v = edit.propose(x[i].part(slice(0, 16)), y[i][:16], u, j, cap)
            vote, taken = row[:2]
            if vote == SHARE and row[7] > row[6] and t > len(clones):
                # Reconstruct the old rule before scoring an alternative.
                replay = plan.replay(fold, seed, order, t)
                old = stream.check(i, 32, x, y, u, v, clones, replay, j)
                if list(vars(old).values()) != row[6:10] or taken != old.accept(vote):
                    raise ValueError("Mismatched legacy state")
                sample = samples(priority(fold, seed, order[:t]), clones)[1]
                check = stream.check(i, 32, x, y, u, v, clones, sample, j)
                den += 1
                ordinary += int(taken == SHARE)
                num += int(check.accept(vote) == SHARE)
            if taken == SHARE:
                u = v
            elif taken == FORK:
                clones[i] = v
            elif taken != KEEP:
                raise ValueError("Unexpected action")
    row = dict(coin=[num, den], original=ordinary)
    print(model, row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    a = parser.parse_args()
    result = {m: fit(m) for m in MODELS}
    if a.register:
        with CAL.open("xb") as f:
            f.write(data(result))
    if CAL.read_bytes() != data(result):
        raise ValueError("Random thresholds differ")


if __name__ == "__main__":
    main()
