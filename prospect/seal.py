"""Freeze the answer matrices before the answer key is opened."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import plan, predict, registration, tasks
from .stream import Report

SEAL = plan.PUBLIC / "commitment.json"


def load(model, k):
    with np.load(predict.path(model, k), allow_pickle=False) as f:
        if int(f["index"]) != k:
            raise ValueError("Invalid trajectory number")
        return {key: f[key] for key in f.files}


def verify_moves(a):
    for name, history in zip(plan.TRAJECTORIES, a["decisions"], strict=True):
        for t, row in enumerate(history):
            move, actual = map(int, row[:2])
            if move > 2 or max(row[2:]) > 16 or (t == 0 and any(row[[4, 5, 8, 9]])):
                raise ValueError("Invalid replay")
            if name.startswith("rule") and move != int(
                np.argmax(Report(*map(int, row[2:6])).scores())
            ):
                raise ValueError("Rule changed")
            audit = Report(*map(int, row[6:]))
            expected = move if name in ("model", "rule", "share", "fork") else audit.accept(move)
            if actual != expected:
                raise ValueError("Inconsistent deployment")
            if name.startswith("share") and move != 1 or name.startswith("fork") and move != 2:
                raise ValueError("Invalid fixed strategy")


def verify(a, base, panel, order):
    p = len(plan.TRAJECTORIES)
    shapes = dict(
        panel=(p, 5, 11, 48),
        bias=(5, 11, 48),
        old=(p, 4, 44, 48),
        alternatives=(44, 2, 55, 48),
        decisions=(p, 44, 10),
        shadow=(44,),
        limits=(p, 44),
    )
    for key, shape in shapes.items():
        if a[key].shape != shape or a[key].dtype != np.uint8:
            raise ValueError("Invalid field " + key)
        if key != "decisions" and a[key].max() > (2 if key == "shadow" else 1):
            raise ValueError("Unexpected contents " + key)
    verify_moves(a)
    table = {i: k for k, i in enumerate(plan.STUDY)}
    start = base[[table[i] for i in panel]]
    if not np.array_equal(start, a["bias"][0]):
        raise ValueError("Initial calibration changed")
    b = plan.TRAJECTORIES.index("checked")
    f = plan.TRAJECTORIES.index("fork")
    if not (np.all(a["panel"][:, 0] == start) and np.all(a["panel"][f] == start)):
        raise ValueError("Unexpected intervention on panel")
    if not np.array_equal(a["old"][f, 1], a["old"][f, 2]):
        raise ValueError("Fork changed after deployment")
    for t, i in enumerate(order):
        pair = a["alternatives"][t, :, table[i]]
        if not (
            np.array_equal(pair[0], a["old"][b, 0, t])
            and np.array_equal(pair[int(a["decisions"][b, t, 1] > 0)], a["old"][b, 1, t])
        ):
            raise ValueError("Inconsistent within-state counterfactual")


def digest(a):
    dig = sha256()
    for key in sorted(a):
        arr = a[key]
        dig.update(tasks.serialize([key, arr.dtype.str, arr.shape]))
        dig.update(arr.tobytes("C"))
    return dig.hexdigest()


def inspect(model):
    baseline = load(model, 0)
    device = baseline["device"].item()
    if (
        device not in ("cpu", "cuda")
        or predict.fingerprint(model, device, registration.check()) != baseline["stamp"].item()
    ):
        raise ValueError("Stale source fingerprint")
    static = baseline["controls"]
    if (
        static.dtype != np.uint8
        or static.max() > 1
        or static.shape != (2, len(plan.STATIC), 55, 48)
    ):
        raise ValueError("Invalid controls")
    hashes = [digest(baseline)]
    for k, (_, _, j, panel, order) in enumerate(plan.runs(), 1):
        a = load(model, k)
        if a["stamp"].item() != baseline["stamp"].item():
            raise ValueError("Mixed dependencies")
        verify(a, static[j, 0], panel, order)
        hashes.append(digest(a))
    return dict(source=baseline["stamp"].item(), hashes=hashes)


def build():
    return dict(protocol=registration.check(), experiments={m: inspect(m) for m in plan.MODELS})


def check(path):
    if json.loads(Path(path).read_bytes()) != build():
        raise ValueError("Predictions changed after commitment")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, help="Write to a new file. Defaults to verifying public hashes."
    )
    args = p.parse_args()
    if args.out:
        body = tasks.serialize(build())
        with args.out.open("xb") as dest:
            dest.write(body)
        print("Committed", sha256(body).hexdigest())
    else:
        check(SEAL)
        print("Matched public predictions")


if __name__ == "__main__":
    main()
