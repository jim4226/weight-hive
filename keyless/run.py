"""Retrieve a saved weight patch without a supplied key. See plan.md for context."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from probation import fresh, predict
from prospect import capture, edit, plan, scale, seal, tasks
from swaptest import run as swap

from . import report, select

HERE = Path("results/keyless")
SPEC = HERE / "protocol.json"
LOCK = HERE / "commitment.json"
LOCAL = Path("cache/keyless")
N = len(plan.STUDY)
FALLBACK = N
PAD = 255


def spec():
    files = [
        Path("keyless") / f
        for f in ("__init__.py", "run.py", "select.py", "report.py", "plan.md")
    ]
    files.append(Path("prospect/plan.py"))
    return tasks.serialize(
        {
            "methods": report.NAMES,
            "swaptest": swap.check(),
            "files": {p.as_posix(): capture.sha(p) for p in files},
        }
    )


def check():
    if SPEC.read_bytes() != spec():
        raise ValueError("Changed keyless protocol")
    return capture.sha(SPEC)


def body(texts):
    x = select.lexical(texts)
    return np.stack([x, x])


def lengths():
    questions = fresh.inputs()
    widths = [len(questions[i]["text"]) for i in plan.STUDY]
    if (
        len(widths) != 55
        or sum(widths) != 1746
        or any(w % 2 or not 16 <= w <= 32 for w in widths)
    ):
        raise ValueError("Wrong fresh question bank")
    return widths


def base_patch(m):
    """Fit each paired private edit independently. No evaluation inputs."""
    reader = scale if m == "large" else predict.predict.engine(m)
    reference = predict.get_original(m, 0)
    labels = tasks.load("practice")
    blocks = tasks.load("inputs")
    names, patches, centers, raw = [], [], [], []
    for i in plan.STUDY:
        stored = reader.read(i)
        names.append(blocks[i]["instruction"])
        radius = (
            0.02 * float(reference["norm"]) / np.linalg.norm(edit.axis(stored["d"]))
        )
        x = edit.convert(stored).part(slice(0, 32))
        y = np.zeros(32, dtype="uint8")
        y[:16] = labels[i][:16]
        patches.append(swap.fit("both", x, y, 0, radius))
        for source, out in (
            (stored["z"][:, :16], centers),
            (body(blocks[i]["text"][:16]), raw),
        ):
            out.append(select.centroid(source.reshape(32, -1)))
    if len(set(names)) != N:
        raise ValueError("Ambiguous exact lookup")
    patches.append(np.zeros_like(patches[0]))
    return names, np.stack(patches), (np.stack(centers), np.stack(raw))


def tables(m):
    """Columns never interact. Carry out all masking before any bank selection."""
    reader = scale if m == "large" else predict.predict.engine(m)
    names, patch, centers = base_patch(m)
    blocks = tasks.load("inputs")
    requests = fresh.inputs()
    calib, query = ([], []), ([], [])
    all_bits, header = [], []
    for i in plan.STUDY:
        stored = reader.read(i)
        future = predict.unpack(predict.LOCAL / "features" / m / f"{i:03d}.npz")
        n = len(requests[i]["text"])
        header.extend([requests[i]["instruction"]] * n)
        view = edit.convert(future)
        score = view.score[..., None] + view.x @ patch.T
        if not np.isfinite(score).all():
            raise ArithmeticError("Nonfinite readout")
        all_bits.append(
            (score > 0).astype("uint8") ^ np.arange(2, dtype="uint8")[:, None, None]
        )
        for side, (cal, test) in enumerate(
            (
                (stored["z"][:, 16:32], future["z"]),
                (body(blocks[i]["text"][16:32]), body(requests[i]["text"])),
            )
        ):
            c, q = select.features(cal.reshape(32, -1), test, centers[side])
            calib[side].append(c)
            query[side].append(q)
    metrics = [
        (np.stack(c), np.concatenate(q, axis=1))
        for c, q in zip(calib, query, strict=True)
    ]
    return names, header, np.concatenate(all_bits, axis=1), metrics


def episodes():
    for ix, (_, _, j, panel, order) in enumerate(plan.runs()):
        for stage, size in enumerate(plan.CHECKS[1:]):
            yield (
                ix,
                stage,
                j,
                [plan.STUDY.index(i) for i in order[:size]],
                [plan.STUDY.index(i) for i in panel],
            )


def owners(widths):
    return np.repeat(np.arange(N), widths)


def select_rows(bank, names, headers, metrics):
    lookup = {names[i]: i for i in bank}
    key = np.array([lookup.get(definition, FALLBACK) for definition in headers])
    base = np.full_like(key, FALLBACK)
    cols = [base, key]
    for c, q in metrics:
        cols.extend(select.route(bank, c, q))
    return np.stack(cols).astype(np.uint8)


def create(m):
    from direct.run import atomic_npz

    stamp = tasks.hashed([check(), swap.source(m)])
    dest = LOCAL / (m + ".npz")
    if dest.exists():
        load(m)
        return
    sizes = lengths()
    owner = owners(sizes)
    names, headers, answers, metrics = tables(m)
    chosen = np.full((80, 4, len(report.NAMES), len(owner)), PAD, dtype="uint8")
    pred = np.full_like(chosen, PAD)
    for ix, stage, j, bank, panel in episodes():
        rows = (
            np.arange(len(owner))
            if stage == 3
            else np.flatnonzero(np.isin(owner, panel))
        )
        ids = select_rows(
            bank,
            names,
            [headers[k] for k in rows],
            [(c, q[j, rows]) for c, q in metrics],
        )
        chosen[ix, stage][:, rows] = ids
        pred[ix, stage][:, rows] = answers[j, rows, ids]
    atomic_npz(dest, stamp=stamp, route=chosen, pred=pred)
    print(m, "keyless routes recorded", flush=True)


def valid(bank, task, route, pred):
    """Test invariants without any final labels."""
    ok = np.isin(task, bank)
    if (
        np.any(pred > 1)
        or not np.isin(route, [*bank, FALLBACK]).all()
        or (route[0] != FALLBACK).any()
        or (route[1] != np.where(ok, task, FALLBACK)).any()
    ):
        raise ValueError("Unavailable or inconsistent specialist")
    for a, b in ((2, 3), (4, 5)):
        if (route[a] == FALLBACK).any() or (
            (route[a] != route[b]) & (route[b] != FALLBACK)
        ).any():
            raise ValueError("Gate changed nearest neighbor")
    for j in range(len(route)):
        if ((route[j] == route) & (pred[j] != pred)).any():
            raise ValueError("One specialist gave two different answers")


def load(m):
    data = predict.unpack(LOCAL / (m + ".npz"))
    owner = owners(lengths())
    if data["stamp"].item() != tasks.hashed([check(), swap.source(m)]):
        raise ValueError("Wrong forecast source")
    predictions, routes = data["pred"], data["route"]
    for a in (predictions, routes):
        if a.shape != (80, 4, 6, len(owner)) or a.dtype != np.uint8:
            raise ValueError("Malformed forecasts")
    for ix, stage, j, bank, panel in episodes():
        mask = np.isin(owner, panel) if stage < 3 else np.ones(len(owner), dtype=bool)
        r = routes[ix, stage]
        p = predictions[ix, stage]
        if (r[:, ~mask] != PAD).any() or (p[:, ~mask] != PAD).any():
            raise ValueError("Unexpected predictions")
        valid(bank, owner[mask], r[:, mask], p[:, mask])
        if j and not np.array_equal(r[4:], routes[ix - 1, stage, 4:]):
            raise ValueError("Raw text retrieval depends on display")
    return data


def manifest():
    return tasks.serialize(
        {
            "protocol": check(),
            "forecasts": {m: seal.digest(load(m)) for m in predict.MODELS},
        }
    )


def counts(data, keys):
    size = lengths()
    if [len(keys[i]) for i in plan.STUDY] != size:
        raise ValueError("Key widths do not match")
    labels = np.concatenate([keys[i] for i in plan.STUDY])
    index = np.cumsum([0] + size)
    owner = owners(size)
    out = np.zeros((N, 5, 6, 3), dtype=np.int64)
    for ix, stage, _, bank, panel in episodes():
        r = data["route"][ix, stage]
        p = data["pred"][ix, stage]
        flags = np.stack((p == labels, r != FALLBACK, r == owner), axis=-1)
        sums = np.add.reduceat(flags, index[:-1], axis=1).transpose(1, 0, 2)
        out[panel, stage] += sums[panel]
        if stage == 3:
            out[bank, 4] += sums[bank]
    return [{"new": row[:4].tolist(), "return": row[4].tolist()} for row in out]


def grade():
    if LOCK.read_bytes() != manifest():
        raise ValueError("Forecasts not sealed or changed")
    keys = fresh.answers()
    for m in predict.MODELS:
        raw = {
            "model": m,
            "commitment": capture.sha(LOCK),
            "sizes": lengths(),
            "rows": counts(load(m), keys),
        }
        result = report.scores(raw)
        predict.write_once(
            Path("runs/keyless") / (m + ".json"),
            tasks.serialize({"raw": raw, "summary": result}),
        )
        print(m, result["methods"]["gate"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "predict", "seal", "verify", "grade"))
    args = p.parse_args()
    if args.stage == "register":
        predict.write_once(SPEC, spec())
        print("Protocol", check())
    elif args.stage == "predict":
        for m in predict.MODELS:
            create(m)
    elif args.stage == "seal":
        predict.write_once(LOCK, manifest())
        print("Sealed", capture.sha(LOCK))
    elif args.stage == "verify":
        if LOCK.read_bytes() != manifest():
            raise ValueError("Commitment changed")
        print("Verified", capture.sha(LOCK))
    else:
        grade()


if __name__ == "__main__":
    main()
