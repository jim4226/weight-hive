"""Run the delayed promotion experiment without reading the new grading key."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from prospect import (
    capture,
    large,
    pace,
    plan,
    predict,
    registration,
    scale,
    seal,
    stream,
    tasks,
)
from prospect.decide import Voter
from prospect.edit import Views, convert, propose

from . import fresh, learn

PUBLIC = Path("results/probation")
LOCAL = Path("cache/probation")
MODELS = ("qwen", "smol", "large")
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "commitment.json"
SOURCE = (
    "plan.md",
    "__init__.py",
    "fresh.py",
    "learn.py",
    "predict.py",
    "grade.py",
    "stats.py",
)
SIZE = 32
BATCH = 12


def protocol():
    files = [Path("probation") / f for f in SOURCE] + [seal.SEAL, large.SEAL]
    return tasks.serialize(
        dict(
            version=1,
            models=MODELS,
            study=registration.check(),
            scale=large.check(),
            questions=fresh.check(),
            policies=learn.NAMES,
            schedule=tasks.hashed(list(plan.runs())),
            files={p.as_posix(): capture.sha(p) for p in files},
        )
    )


def checked():
    if SPEC.read_bytes() != protocol():
        raise ValueError("Protocol or questions changed")
    return capture.sha(SPEC)


def write_once(dest, data):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with dest.open("xb") as out:
            out.write(data)
    if dest.read_bytes() != data:
        raise ValueError("Stale record " + str(dest))


def path(model, run):
    return LOCAL / "predictions" / model / f"{run:03d}.npz"


def unpack(dest):
    with np.load(dest, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def original(model):
    filename = large.SEAL if model == "large" else seal.SEAL
    return json.loads(filename.read_bytes())["experiments"][model]


def get_original(model, k):
    data = seal.load(model, k)
    if seal.digest(data) != original(model)["hashes"][k]:
        raise ValueError("Prior decision file differs")
    return data


def record_questions(m, unit):
    from hive.online_data import FeatureReader

    n = len(unit["text"])
    text = [capture.prompt(unit, r, flip) for flip in (0, 1) for r in range(n)]
    lens = [len(t) for t in m.tokenizer(text, add_special_tokens=False)["input_ids"]]
    order = np.argsort(lens, kind="stable")
    z = np.empty((len(text), m.weight.shape[1]), np.float32)
    r = np.empty((len(text), m.weight.shape[0]), np.float32)
    with m.torch.inference_mode(), FeatureReader(m.core) as reader:
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            enc = m.encode([text[i] for i in rows])
            if enc.input_ids.shape[1] > 2048:
                raise ValueError("Too long")
            f = reader(enc)
            z[rows], r[rows] = f.z, f.residual
    if not m.restored():
        raise ValueError("Dirty projection")
    return dict(z=z.reshape(2, n, -1), r=r.reshape(2, n, -1), eps=m.eps, d=m.d)


def banks(m, model, source, stamp):
    from direct.run import atomic_npz

    x, query, hashes = {}, {}, {}
    for i in plan.STUDY:
        data = source.read(i)
        if not np.array_equal(data["d"], m.d) or float(data["eps"]) != m.eps:
            raise ValueError("Different backbone")
        v = convert(data)
        x[i] = Views(v.x[:, :48].copy(), v.score[:, :48].copy())
    for i, unit in fresh.inputs().items():
        dest = LOCAL / "features" / model / f"{i:03d}.npz"
        if not dest.exists():
            atomic_npz(dest, **record_questions(m, unit), stamp=stamp, index=i)
        data = unpack(dest)
        if data["stamp"].item() != stamp or int(data["index"]) != i:
            raise ValueError("Stale feature set")
        validate_features(data, len(unit["text"]), m.d, m.eps)
        hashes[i] = seal.digest(data)
        query[i] = convert(data)
        if query[i].score.shape != (2, len(unit["text"])):
            raise ValueError("Incorrect example count")
    y = {
        i: np.asarray(z)
        for i, z in enumerate(tasks.load("practice"))
        if i in plan.STUDY
    }
    return x, y, query, tasks.hashed([stamp, hashes])


def display(q, i, w, j):
    a = np.full(SIZE, 2, dtype=np.uint8)
    if i in q:
        a[: q[i].score.shape[1]] = q[i].response(w, j)
    return a


def controls(order, x, y, j, limit):
    clones, full, ranks = {}, {}, {}
    u = np.zeros(x[order[0]].x.shape[-1])
    for t, k in enumerate(order):
        v = propose(x[k].part(slice(0, 16)), y[k][:16], u, j, limit)
        clones[k] = v
        full[k] = propose(x[k], y[k], u, j, limit)
        holdout = x[k].part(slice(16, 48))
        ranks[k] = (
            stream.counts(holdout, v, j, y[k][16:])
            - stream.counts(holdout, u, j, y[k][16:]),
            t,
        )
    return (
        learn.Trace([u] * 45, {}, {}, None, {}),
        learn.Trace([u] * 45, clones, {}, None, ranks),
        learn.Trace([u] * 45, full, {}, None, {}),
    )


def project(h, q, panel, order, j):
    """Read the fresh questions only after training. Sentinel 2 means absent."""

    def by(weights, idxs):
        return np.stack(
            [display(q, k, w, j) for w, k in zip(weights, idxs, strict=True)]
        )

    def at(u):
        return by([u] * len(panel), panel)

    probes = np.stack([at(h.parents[t]) for t in plan.CHECKS])
    first = by(h.parents[:-1], order)
    final = h.parents[-1]
    end = by([h.clones.get(k, final) for k in order], order)
    served = learn.serving_set(h.ranks)
    cap = by([h.clones[k] if k in served else final for k in order], order)
    # Tasks above the serving cap fall back to the final parent. We also keep its answers.
    incumbent = by([final] * len(order), order)
    return probes, first, end, cap, incumbent


def episode(spec, x, y, q, limit, budget, voter, reference):
    fold, seed, j, panel, order = spec
    practice = {k: x[k] for k in order}
    labels = {k: y[k] for k in order}
    replays = predict.sample(fold, seed)
    runs = [
        learn.learn(tag, practice, labels, order, replays, j, limit, budget, voter)
        for tag in learn.POLICIES
    ]
    if not np.array_equal(runs[0].paths[:, :10], reference):
        raise RuntimeError("Checked trajectory differs from the original forecast")
    paths = np.stack([h.paths for h in runs])
    shadows = np.full((44, 2, len(panel), SIZE), 2, dtype=np.uint8)
    for t, (before, edit) in runs[learn.POLICIES.index("probation")].admissions.items():
        for i, w in enumerate([before, edit]):
            shadows[t, i] = [display(q, k, w, j) for k in panel]
    runs.extend(controls(order, practice, labels, j, limit))
    data = [project(h, q, panel, order, j) for h in runs]
    arrays = [np.stack(bucket) for bucket in zip(*data, strict=True)]
    kept = np.array(
        [[k in learn.serving_set(h.ranks) for k in order] for h in runs], dtype=np.uint8
    )
    return dict(
        paths=paths,
        shadows=shadows,
        kept=kept,
        **dict(zip(("probes", "first", "end", "cap", "parent"), arrays, strict=True)),
    )


def run(model, assets):
    from direct.run import atomic_npz

    start = time.monotonic()
    lock = checked()
    source = scale if model == "large" else predict.engine(model)
    orig = get_original(model, 0)
    prior = (
        large.fingerprint()
        if model == "large"
        else predict.fingerprint(model, "cuda", registration.check())
    )
    if prior != orig["stamp"].item():
        raise ValueError("Expected the same local backbone features")
    m = source.start(assets, "cuda")
    pace.throttle(m)
    judge = Voter(m)
    magnitude = float(m.weight.double().norm())
    if float(orig["norm"]) != magnitude:
        raise ValueError("Different checkpoint")
    limit = 0.02 * magnitude / np.linalg.norm(judge.axis)
    x, y, q, stamp = banks(m, model, source, tasks.hashed([lock, model, prior]))
    print(
        model,
        "fresh questions",
        len(q),
        "seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    for k, spec in enumerate(plan.runs(), 1):
        dest = path(model, k)
        if not dest.exists():
            reference = get_original(model, k)["decisions"][
                plan.TRAJECTORIES.index("checked")
            ]
            data = episode(spec, x, y, q, limit, 0.01 * magnitude, judge, reference)
            if not m.restored():
                raise RuntimeError("Unrestored base layer")
            atomic_npz(dest, **data, stamp=stamp, index=k)
        vals = unpack(dest)
        if vals["stamp"].item() != stamp or vals["index"].item() != k:
            raise ValueError("Stale run")
        print(
            model,
            k,
            "seconds",
            round(time.monotonic() - start, 1),
            judge.features.cache_info(),
            flush=True,
        )


def validate_features(data, size, d, eps):
    if (
        not np.array_equal(data["d"], d)
        or float(data["eps"]) != float(eps)
        or not np.isfinite(data["z"]).all()
        or not np.isfinite(data["r"]).all()
        or data["z"].shape[:2] != (2, size)
        or data["r"].shape != (2, size, len(d))
    ):
        raise ValueError("Invalid fresh features")


def feature_commitment(s, model, widths):
    prior = original(model)["source"]
    engine = scale if model == "large" else predict.engine(model)
    source = engine.read(plan.STUDY[0])
    expected = tasks.hashed([s, model, prior])
    pieces = {}
    for i, size in widths.items():
        data = unpack(LOCAL / "features" / model / f"{i:03d}.npz")
        if data["stamp"].item() != expected or int(data["index"]) != i:
            raise ValueError("Changed feature provenance")
        validate_features(data, size, source["d"], source["eps"])
        if data["z"].shape[-1] != source["z"].shape[-1]:
            raise ValueError("Different projection size")
        pieces[i] = seal.digest(data)
    return tasks.hashed([expected, pieces])


def manifest():
    from .grade import validate

    s = checked()
    out = {}
    widths = {k: len(t["text"]) for k, t in fresh.inputs().items()}
    for model in MODELS:
        parts = []
        required = feature_commitment(s, model, widths)
        for k, spec in enumerate(plan.runs(), 1):
            data = unpack(path(model, k))
            if int(data["index"]) != k:
                raise ValueError("Invalid record")
            validate(data, spec, widths)
            if data["stamp"].item() != required:
                raise ValueError("Inconsistent source")
            ref = get_original(model, k)["decisions"][
                plan.TRAJECTORIES.index("checked")
            ]
            if not np.array_equal(data["paths"][0, :, :10], ref):
                raise ValueError("Original votes changed")
            parts.append(seal.digest(data))
        out[model] = dict(stamp=required, hashes=parts)
    return tasks.serialize(dict(protocol=s, experiments=out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cmd", choices=("register", "predict", "seal", "verify"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--model", choices=MODELS)
    args = cli.parse_args()
    if args.cmd == "predict":
        if not args.model:
            cli.error("choose --model")
        run(args.model, args.assets)
    elif args.cmd == "register":
        write_once(SPEC, protocol())
        print("Protocol", checked())
    elif args.cmd == "seal":
        write_once(LOCK, manifest())
        print("Sealed", capture.sha(LOCK))
    else:
        if LOCK.read_bytes() != manifest():
            raise ValueError("Changed forecasts")
        print("Verified", capture.sha(LOCK))
