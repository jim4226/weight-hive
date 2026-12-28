"""Randomize only admission. Practice, fitting, checks and scoring remain paired."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from probation import fresh, learn
from probation import predict as base
from prospect import (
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
from prospect.stream import FORK, KEEP, SHARE

from . import summary as s

CACHE = Path("cache/gateluck")
REFERENCE = learn.POLICIES.index("probation")


def trajectory(tag, x, y, order, replays, j, limit, voter, fold, seed):
    """Same operations as learn('probation'), except for the single admission branch."""
    if (
        tag not in s.GATES
        or not order
        or len(set(order)) != len(order)
        or len(replays) != len(order)
        or set(x) != set(order)
        or set(y) != set(order)
        or j not in (0, 1)
    ):
        raise ValueError("Invalid practice schedule")
    u = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
    parents, clones, trials, ranks = [u], {}, {}, {}
    rows = np.full((len(order), 13), -1, np.int16)
    positive = earlier = 0
    for t, key in enumerate(order):
        # parents[t] already fixes the first-contact prediction. Draw before
        # looking at the fit outcomes of the task that has just arrived.
        pending = t > 0 and rows[t - 1, 1] == SHARE
        if pending:
            install = s.admit(tag, fold, seed, j, t - 1, positive, earlier)
        if (
            x[key].score.shape != (2, 48)
            or y[key].shape != (48,)
            or any(i not in order[:t] or not 0 <= k < 16 for i, k in replays[t])
        ):
            raise ValueError("Expected practice blocks and earlier replay keys")
        fit, truth = x[key].part(slice(0, 16)), y[key][:16]
        if pending:
            old = order[t - 1]
            candidate = clones[old]
            trials[t - 1] = (u, candidate)
            before = stream.counts(fit, u, j, truth)
            after = stream.counts(fit, candidate, j, truth)
            rows[t - 1, 11:] = before, after
            positive += int(after > before)
            earlier += 1
            if install:
                u = clones.pop(old)
                del ranks[old]
                rows[t - 1, 10] = SHARE
        v = learn.propose(fit, truth, u, j, limit)
        probe = stream.check(key, 16, x, y, u, v, clones, replays[t], j)
        vote = voter.choose(u, probe.scores())
        audit = stream.check(key, 32, x, y, u, v, clones, replays[t], j)
        initial = learn.audit_action("probation", vote, audit)
        if initial != KEEP:
            clones[key] = v
            ranks[key] = learn.gain(probe, audit), t
        rows[t, :11] = [
            vote,
            initial,
            *vars(probe).values(),
            *vars(audit).values(),
            KEEP if initial == KEEP else FORK,
        ]
        parents.append(u)
    return learn.Trace(parents, clones, trials, rows, ranks)


def episode(spec, x, y, q, limit, budget, voter):
    # The common signature accepts the student's budget. These voters do not learn.
    fold, seed, j, panel, order = spec
    practice = {key: x[key] for key in order}
    labels = {key: y[key] for key in order}
    replays = predict.sample(fold, seed)
    paths, answers = [], []
    for tag in s.GATES:
        h = trajectory(tag, practice, labels, order, replays, j, limit, voter, fold, seed)
        paths.append(h.paths)
        answers.append(base.project(h, q, panel, order, j))
    arrays = [np.stack(bucket) for bucket in zip(*answers, strict=True)]
    return dict(paths=np.stack(paths), **dict(zip(s.FIELDS, arrays, strict=True)))


def path(model, k):
    return CACHE / model / f"{k:03d}.npz"


def checked():
    base.checked()
    if s.SPEC.read_bytes() != s.protocol():
        raise ValueError("Random admission protocol changed")
    return s.sha(s.SPEC)


def predict_one(model, judge, x, y, q, limit, budget, stamp, k, spec):
    """Optional same-process hook. Pass the exact outputs of probation.predict.banks."""
    from direct.run import atomic_npz

    if model not in s.MODELS or not 1 <= k <= len(s.RUNS) or spec != s.RUNS[k - 1]:
        raise ValueError("Unknown model or trajectory")
    token = s.stamp(checked(), model, stamp)
    dest = path(model, k)
    if dest.exists():
        old = base.unpack(dest)
        if old["stamp"].item() != token or int(old["index"]) != k:
            raise ValueError("Stale random-control run")
        return
    data = episode(spec, x, y, q, limit, budget, judge)
    if not judge.machine.restored():
        raise RuntimeError("Projection changed during replay")
    atomic_npz(dest, **data, stamp=token, index=k)


def predict_model(model, assets):
    lock = base.checked()
    original = base.get_original(model, 0)
    prior = (
        large.fingerprint()
        if model == "large"
        else predict.fingerprint(model, "cuda", registration.check())
    )
    if prior != original["stamp"].item():
        raise ValueError("Changed original features")
    if not all(base.path(model, k).is_file() for k in range(1, len(s.RUNS) + 1)):
        raise ValueError("Run probation prediction for this model first")
    widths = {int(i): n for i, n in fresh.metadata()["counts"].items()}
    # Require the complete, previously cached bank before loading the model.
    required = base.feature_commitment(lock, model, widths)
    source = scale if model == "large" else predict.engine(model)
    m = source.start(assets, "cuda")
    pace.throttle(m)
    judge = Voter(m)
    norm = float(m.weight.double().norm())
    if norm != float(original["norm"]):
        raise ValueError("Changed projection")
    limit = 0.02 * norm / np.linalg.norm(judge.axis)
    x, y, q, stamp = base.banks(m, model, source, tasks.hashed([lock, model, prior]))
    if stamp != required:
        raise ValueError("Changed probation feature bank")
    for k, spec in enumerate(s.RUNS, 1):
        predict_one(model, judge, x, y, q, limit, 0.01 * norm, stamp, k, spec)
        print(model, k, "of", len(s.RUNS), flush=True)


def record(rows):
    """Encode aggregate gate outcomes, never individual predictions or answers."""
    codes = []
    for t, row in enumerate(rows):
        vote, initial = map(int, row[:2])
        final, before, after = map(int, row[10:])
        audit = stream.Report(*map(int, row[6:10]))
        if (
            initial != learn.audit_action("probation", vote, audit)
            or min(row[2:10]) < 0
            or max(row[2:10]) > 16
            or (not t and any(row[[4, 5, 8, 9]]))
        ):
            raise ValueError("Changed pre-gate decision")
        if initial == SHARE and t + 1 < len(rows):
            if (
                final not in (SHARE, FORK)
                or not 0 <= min(before, after) <= max(before, after) <= 16
            ):
                raise ValueError("Invalid next-task check")
            code = "a" if final == SHARE else "r"
            codes.append(code.upper() if after > before else code)
        else:
            if (before, after) != (-1, -1) or final != (FORK if initial == SHARE else initial):
                raise ValueError("Unexpected next-task check or final placement")
            codes.append(("k", "p", "f")[initial])
    return "".join(codes)


def validate(data, spec, widths, reference):
    """Agreement must extend through the first different gate's incoming prediction."""
    _, _, _, panel, order = spec
    count = len(s.GATES)
    if data["paths"].shape != (count, 44, 13) or data["paths"].dtype != np.int16:
        raise ValueError("Bad trajectory shape")
    for field in s.FIELDS:
        keys = panel if field == "panel" else order
        mask = np.arange(base.SIZE) < np.array([widths.get(k, 0) for k in keys])[:, None]
        shape = (count, 5, 11, 32) if field == "panel" else (count, 44, 32)
        a = data[field]
        if a.shape != shape or a.dtype != np.uint8 or a.max() > 2 or not np.all((a != 2) == mask):
            raise ValueError("Invalid padded predictions")
    prior = reference["paths"][REFERENCE]
    for k, tag in enumerate(s.GATES):
        rows = data["paths"][k]
        s.account(tag, spec, record(rows))
        frozen = rows[:, 10] == FORK
        ranks = {t: (int(r[3] - r[2] + r[7] - r[6]), t) for t, r in enumerate(rows) if frozen[t]}
        chosen = np.isin(np.arange(44), list(learn.serving_set(ranks)))
        end, parent = data["end"][k], data["parent"][k]
        if not (
            np.array_equal(end[~frozen], parent[~frozen])
            and np.array_equal(data["cap"][k], np.where(chosen[:, None], end, parent))
        ):
            raise ValueError("Wrong specialist placement")
        diff = np.flatnonzero(rows[:, 10] != prior[:, 10])
        if not len(diff):
            if not np.array_equal(rows, prior) or any(
                not np.array_equal(
                    data[f][k], reference["probes" if f == "panel" else f][REFERENCE]
                )
                for f in s.FIELDS
            ):
                raise ValueError("Same admissions must reproduce probation")
            continue
        t = int(diff[0])
        equal = np.array_equal
        if not (
            rows[t, 1] == SHARE
            and equal(rows[:t], prior[:t])
            and equal(rows[t, :10], prior[t, :10])
            and equal(rows[t, 11:], prior[t, 11:])
            and equal(data["first"][k, : t + 2], reference["first"][REFERENCE, : t + 2])
            and all(
                equal(data["panel"][k, b], reference["probes"][REFERENCE, b])
                for b, step in enumerate(plan.CHECKS)
                if step <= t + 1
            )
        ):
            raise ValueError("Diverged before the first different admission")


def manifest():
    protocol_id = checked()
    if base.LOCK.read_bytes() != base.manifest():
        raise ValueError("Verify the sealed probation forecasts first")
    original = json.loads(base.LOCK.read_bytes())["experiments"]
    widths = {int(i): n for i, n in fresh.metadata()["counts"].items()}
    experiments = {}
    for model in s.MODELS:
        prior = original[model]
        expected = s.stamp(protocol_id, model, prior["stamp"])
        hashes = []
        for k, spec in enumerate(s.RUNS, 1):
            ref = base.unpack(base.path(model, k))
            data = base.unpack(path(model, k))
            if (
                seal.digest(ref) != prior["hashes"][k - 1]
                or data["stamp"].item() != expected
                or int(data["index"]) != k
            ):
                raise ValueError("Stale trajectory")
            validate(data, spec, widths, ref)
            hashes.append(seal.digest(data))
        experiments[model] = {"stamp": expected, "hashes": hashes}
    return tasks.serialize(
        {"protocol": protocol_id, "probation": s.sha(base.LOCK), "experiments": experiments}
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cmd", choices=("register", "predict", "seal", "verify"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--model", choices=s.MODELS, help="Default to all three models")
    args = cli.parse_args()
    if args.cmd == "register":
        base.checked()
        base.write_once(s.SPEC, s.protocol())
        print("Protocol", checked())
    elif args.cmd == "predict":
        checked()
        for model in (args.model,) if args.model else s.MODELS:
            predict_model(model, args.assets)
            gc.collect()
    elif args.cmd == "seal":
        base.write_once(s.LOCK, manifest())
        print("Sealed", s.sha(s.LOCK))
    elif s.LOCK.read_bytes() != manifest():
        raise ValueError("Forecasts changed after commitment")
    else:
        print("Verified", s.sha(s.LOCK))


if __name__ == "__main__":
    main()
