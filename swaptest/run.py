"""Forecast and seal a controlled test of label-order augmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from probation import fresh, predict
from prospect import capture, edit, paired_fit, plan, scale, seal, tasks

from .summary import NAMES, scores

PUBLIC = Path("results/swaptest")
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "commitment.json"
LOCAL = Path("cache/swaptest")


def spec():
    inputs = [
        Path("swaptest") / name
        for name in ("__init__.py", "run.py", "plan.md", "summary.py")
    ]
    inputs.extend([Path("prospect/paired_fit.py")])
    return tasks.serialize(
        dict(
            methods=NAMES,
            probation=predict.checked(),
            files={k.as_posix(): capture.sha(k) for k in inputs},
        )
    )


def check():
    if SPEC.read_bytes() != spec():
        raise ValueError("Changed protocol")
    return capture.sha(SPEC)


def fit(mode, x, y, j, limit):
    if (
        mode not in NAMES
        or j not in (0, 1)
        or x.score.shape != (2, 32)
        or y.shape != (32,)
    ):
        raise ValueError("Expected only first 32 practice labels")
    u = np.zeros(x.x.shape[-1])
    if mode == "base":
        return u
    if mode in ("one", "more"):
        size = 16 if mode == "one" else 32
        return edit.propose(x.part(slice(0, size)), y[:size], u, j, limit)
    # Order canonicalization in the paired fit removes any dependence on row order.
    views = (0, 1) if mode == "both" else (j, j)
    z = np.concatenate([x.x[o, :16] for o in views])
    targets = np.concatenate(
        [4.0 * (y[:16].astype(int) ^ o) - 2.0 - x.score[o, :16] for o in views]
    )
    return paired_fit.solve(z, targets, limit)


def answer(training, labels, q, limit):
    a = np.empty((len(NAMES), 2, 2, q.score.shape[-1]), dtype="uint8")
    for k, mode in enumerate(NAMES):
        for j in (0, 1):
            u = fit(mode, training, labels, j, limit)
            for reverse in (0, 1):
                a[k, j, reverse] = q.response(u, j ^ reverse)
    return a


def file(m):
    return LOCAL / (m + ".npz")


def source(m):
    widths = {k: len(t["text"]) for k, t in fresh.inputs().items()}
    return tasks.hashed(
        [check(), m, predict.feature_commitment(predict.checked(), m, widths)]
    )


def create(m):
    from direct.run import atomic_npz

    stamp = source(m)
    if file(m).exists():
        load(m)
        return
    original = scale if m == "large" else predict.predict.engine(m)
    norm = float(predict.get_original(m, 0)["norm"])
    label = tasks.load("practice")
    records = []
    for key in plan.STUDY:
        v = original.read(key)
        test = predict.unpack(predict.LOCAL / "features" / m / f"{key:03d}.npz")
        a = edit.convert(v).part(slice(0, 32))
        b = edit.convert(test)
        limit = 0.02 * norm / np.linalg.norm(edit.axis(v["d"]))
        records.append(answer(a, np.array(label[key][:32]), b, limit))
    atomic_npz(file(m), pred=np.concatenate(records, axis=-1), stamp=stamp)


def load(m):
    data = predict.unpack(file(m))
    a = data["pred"]
    if (
        data["stamp"].item() != source(m)
        or a.dtype != np.uint8
        or a.shape != (5, 2, 2, 1746)
        or a.max() > 1
    ):
        raise ValueError("Unknown forecast source")
    for tag in ("base", "both"):
        h = a[NAMES.index(tag)]
        if not np.array_equal(h[0], h[1, ::-1]):
            raise ValueError("Fitting order changed a control")
    # Independent cross-check on one completed task stream per display.
    slots = {}
    start = 0
    for i, unit in sorted(fresh.inputs().items()):
        end = start + len(unit["text"])
        slots[i] = slice(start, end)
        start = end
    for k, (_, _, j, _, order) in enumerate(plan.runs(), 1):
        if k > 2:
            break
        h = predict.unpack(predict.path(m, k))
        for t, i in enumerate(order):
            for name, idx in (("base", -3), ("one", -2)):
                row = a[NAMES.index(name), j, 0, slots[i]]
                if not np.array_equal(row, h["end"][idx, t, : len(row)]):
                    raise ValueError("Independent specialist predictions disagree")
    return data


def manifest():
    return tasks.serialize(
        dict(
            protocol=check(),
            forecasts={m: seal.digest(load(m)) for m in predict.MODELS},
        )
    )


def cells(a, keys):
    table = {mode: [] for mode in NAMES}
    start = 0
    for i in plan.STUDY:
        y = np.asarray(keys[i])
        end = start + len(y)
        hits = a[..., start:end] == y
        cell = 2 * hits[:, :, 0, :].astype(int) + hits[:, :, 1, :]
        for name, rows in zip(NAMES, cell, strict=True):
            table[name].append([np.bincount(r, minlength=4).tolist() for r in rows])
        start = end
    if a.shape[-1] != start:
        raise ValueError("Keys do not cover all forecasts")
    return table


def grade():
    if LOCK.read_bytes() != manifest():
        raise ValueError("Changed forecast")
    truth = fresh.answers()
    for m in predict.MODELS:
        data = load(m)
        raw = dict(
            commitment=capture.sha(LOCK),
            model=m,
            sizes=[len(truth[i]) for i in plan.STUDY],
            cells=cells(data["pred"], truth),
        )
        result = scores(raw)
        predict.write_once(
            Path("runs/swaptest") / (m + ".json"),
            tasks.serialize(dict(raw=raw, summary=result)),
        )
        print(m, result["both_minus"]["one"]["both"], result["crossover"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command", choices=["register", "predict", "seal", "verify", "grade"]
    )
    args = cli.parse_args()
    if args.command == "register":
        predict.write_once(SPEC, spec())
        print(check())
    elif args.command == "predict":
        for model in predict.MODELS:
            create(model)
    elif args.command == "seal":
        predict.write_once(LOCK, manifest())
        print(capture.sha(LOCK))
    elif args.command == "verify":
        if manifest() != LOCK.read_bytes():
            raise ValueError("Changed forecast")
        print("Verified", capture.sha(LOCK))
    else:
        grade()
