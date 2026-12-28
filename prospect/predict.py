"""Run independent trajectories, writing ungraded outputs to ignored local files.

The learner takes a dictionary of practice data for just the 44 accessible tasks.
All evaluation requests are read-only and happen after each trajectory completes.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from . import capture, demos, plan, registration, stream, tasks
from .decide import Voter
from .edit import Views, convert, propose
from .fetch import ROOT
from .pace import throttle
from .teacher import Student

STORE = ROOT / "predictions"


def path(model, key):
    return STORE / model / f"{key}.npz"


def engine(name):
    if name == "qwen":
        return capture
    if name == "smol":
        from . import second

        return second
    raise ValueError("Unknown checkpoint")


def bank(source, m):
    """Keep the final questions in a separate bank from the practice inputs."""
    practice, query = {}, {}
    for i in plan.STUDY:
        data = source.read(i)
        if not np.array_equal(data["d"], m.d) or float(data["eps"]) != m.eps:
            raise ValueError("Changed checkpoint")
        features = convert(data)
        for dest, sl in ((practice, slice(0, 48)), (query, slice(48, 96))):
            view = features.part(sl)
            dest[i] = Views(view.x.copy(), view.score.copy())
    return practice, query


def static(x, y, q, demos_for_model, limit):
    """Cold start and within-task controls. Order-aligned, no parent carryover."""
    a = np.empty((2, len(plan.STATIC), len(plan.STUDY), 48), dtype="uint8")
    zeros = np.zeros(x[plan.STUDY[0]].x.shape[-1])
    for k, i in enumerate(plan.STUDY):
        combined = stream.proxy(q[i], zeros)
        for j in (0, 1):
            edit = propose(x[i], y[i], zeros, j, limit)
            shift = x[i].score[j, :16].mean()
            a[j, :, k] = np.stack(
                [
                    q[i].response(zeros, j),
                    combined,
                    (q[i].score[j] > shift).astype("uint8") ^ j,
                    q[i].response(edit, j),
                    demos_for_model[k, j],
                ]
            )
    return a


def history_predictions(history, q, panel, order, j):
    """Read a fixed panel at all checkpoints and old task keys on three occasions."""
    before, immediate, final, cross = [], [], [], []
    for key, z in zip(order, history.records, strict=True):
        new = z.candidate if z.action != stream.KEEP else z.before
        last = history.clones.get(key, history.final)
        before.append(q[key].response(z.before, j))
        immediate.append(q[key].response(new, j))
        final.append(q[key].response(last, j))
        cross.append(q[key].response(last, 1 - j))
    checkpoints = np.array(
        [[q[key].response(history.after(t), j) for key in panel] for t in plan.CHECKS]
    )
    return np.stack([before, immediate, final, cross]), checkpoints


def alternatives(h, q, j):
    """Freeze paired shadow answers under each parent and proposal, without labels.

    The analysis will exclude earlier frozen specialists from possible externalities.
    No shadow query is served back to the learner.
    """
    u = np.stack([[z.before, z.candidate] for z in h.records]).reshape(88, -1)
    by_task = []
    for i in plan.STUDY:
        pred = q[i].score[j] + u @ q[i].x[j].T
        by_task.append((pred > 0).astype("uint8") ^ j)
    return np.stack(by_task, axis=1).reshape(44, 2, 55, 48)


@lru_cache(maxsize=4)
def sample(fold, seed):
    order = plan.schedule(fold, seed)[1]
    return tuple(plan.replay(fold, seed, order, t) for t in range(len(order)))


def episode(fold, seed, j, panel, order, x, y, q, limit, budget, voter, trace=False):
    access = {i: x[i] for i in order}
    key = {i: y[i] for i in order}
    replays = sample(fold, seed)
    audits, ret, novel, clipped = [], [], [], []
    # A label-free transfer control estimating a constant letter preference on
    # the first 16 inputs of earlier tasks, without seeing panel inputs in fitting.
    bias = []
    for t in plan.CHECKS:
        shift = np.mean([access[k].score[j, :16] for k in order[:t]]) if t else 0.0
        bias.append([(q[k].score[j] > shift).astype("uint8") ^ j for k in panel])
    out = {"bias": np.array(bias)}
    for tag in plan.TRAJECTORIES:
        judge = Student(voter, budget, trace) if tag == "student" else voter
        h = stream.play(
            tag,
            access,
            None if tag == "blind" else key,
            order,
            replays,
            j,
            limit,
            judge,
            fold,
            seed,
        )
        past, unseen = history_predictions(h, q, panel, order, j)
        ret.append(past)
        novel.append(unseen)
        audits.append([z.row() for z in h.records])
        clipped.append([int(np.linalg.norm(z.candidate) >= limit * (1 - 1e-9)) for z in h.records])
        if tag == "checked":
            out["alternatives"] = alternatives(h, q, j)
        if tag == "student":
            out["shadow"] = np.array(judge.shadow, dtype="uint8")
        if trace and tag in ("checked", "student"):
            out[tag + "_weights"] = np.stack([[z.before, z.candidate] for z in h.records])
            if tag == "student":
                out["policy_weights"] = np.stack(judge.states)
    return dict(
        **out,
        decisions=np.array(audits, dtype="uint8"),
        limits=np.array(clipped, dtype="uint8"),
        old=np.stack(ret),
        panel=np.stack(novel),
    )


def fingerprint(model, device, spec):
    source = engine(model)
    reader = demos.FOLDER / f"{model}.npy"
    return tasks.hashed(
        [
            spec,
            model,
            device,
            capture.sha(reader),
            *[capture.sha(source.name(i)) for i in plan.STUDY],
        ]
    )


def run(model, assets, device):
    from direct.run import atomic_npz

    spec = registration.check()
    source = engine(model)
    reader = demos.FOLDER / f"{model}.npy"
    demo = demos.read(reader)
    start = time.monotonic()
    m = source.start(assets, device)
    throttle(m)
    voter = Voter(m)
    magnitude = float(m.weight.double().norm())
    limit = 0.02 * magnitude / np.linalg.norm(voter.axis)
    x, q = bank(source, m)
    y = {i: np.asarray(group) for i, group in enumerate(tasks.load("practice")) if i in plan.STUDY}
    stamp = fingerprint(model, device, spec)
    print(model, "input digest", stamp, "elapsed", round(time.monotonic() - start, 2), flush=True)
    for k, specification in enumerate([None, *plan.runs()]):
        dest = path(model, k)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as f:
                if f["stamp"].item() != stamp or f["index"].item() != k:
                    raise ValueError("Mismatched run")
            continue
        if k == 0:
            data = dict(controls=static(x, y, q, demo, limit), norm=magnitude, device=device)
        else:
            data = episode(*specification, x, y, q, limit, 0.01 * magnitude, voter, trace=(k == 1))
        atomic_npz(dest, **data, stamp=stamp, index=k)
        m.restored()
        print(
            model,
            "completed",
            k,
            round(time.monotonic() - start, 2),
            voter.features.cache_info(),
            flush=True,
        )
    if device == "cuda":
        print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6, 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=plan.MODELS)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    run(a.model, a.assets, a.device)


if __name__ == "__main__":
    main()
