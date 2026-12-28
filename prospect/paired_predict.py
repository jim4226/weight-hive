"""Secondary predictions and their checksums, without opening any scoring key."""

import argparse
from pathlib import Path
import time

import numpy as np

from . import capture, large, pace, plan, predict, registration, scale, seal, tasks
from .decide import Voter
from .fetch import ROOT
from .paired_fit import choices, parts, play, pooled, reconstruct
from .paired_plan import INITIAL, MODELS, OFFERED, POOLED, POLICIES, SEAL, SPEC


def specification():
    files = (
        "pairs.md",
        "grade.py",
        "analysis.py",
        "paired_plan.py",
        "paired_fit.py",
        "paired_predict.py",
        "paired_grade.py",
        "paired_summary.py",
    )
    return tasks.serialize(
        dict(
            protocol=registration.check(),
            supplement=large.check(),
            policies=POLICIES,
            files={"prospect/" + f: capture.sha(Path("prospect") / f) for f in files},
        )
    )


def lock():
    if specification() != SPEC.read_bytes():
        raise ValueError("Changed secondary plan")
    return capture.sha(SPEC)


def archive(model, k):
    return ROOT / "pairs" / model / f"{k}.npz"


def unpack(model, k):
    with np.load(archive(model, k), allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def evaluate(query, panel, order, histories, coefficients):
    """Use the same parent for opposite displays and keep specialization on returns."""
    terminal, panel_answers, directions, hybrids = [], [], [], []
    for tag in POLICIES:
        if tag in POOLED:
            idx = POOLED.index(tag)
            weights = [(w[:, idx], 0.0) if idx < 2 else (None, b) for w, b in coefficients]
            clones = {}
        else:
            h = histories[tag]
            weights = [(h.after(t), 0.0) for t in plan.CHECKS]
            clones = h.clones
        # Reading one example in both displays is a diagnostic. The deployed
        # prediction still uses only the scheduled display for that trajectory.
        answers, signs, hybrid = [], [], []
        for i in panel:
            q = query[i]
            raw = [q.score + q.x @ w if w is not None else q.score - b for w, b in weights]
            answers.append([choices(r) for r in raw])
            # A scalar cancels in the contrast exactly in real arithmetic.
            compare = [q.score] * len(raw) if tag == "constant" else raw
            signs.append([(r[0] > r[1]).astype("uint8") for r in compare])
            hybrid.append(parts(raw[0], raw[-1]))
        panel_answers.append(np.stack(answers, axis=2))
        directions.append(np.stack(signs, axis=1))
        hybrids.append(np.stack(hybrid, axis=2))
        w, b = weights[-1]
        ret = []
        for i in order:
            q = query[i]
            v = clones.get(i, w)
            ret.append(choices(q.score + q.x @ v if v is not None else q.score - b))
        terminal.append(np.stack(ret, axis=1))
    return dict(
        panel=np.stack(panel_answers),
        direction=np.stack(directions),
        hybrid=np.stack(hybrids),
        terminal=np.stack(terminal),
    )


def predict_one(run, practice, labels, query, limit, voter, previous, fitted):
    fold, seed, j, panel, order = run
    access = {i: practice[i] for i in order}
    keys = {i: labels[i] for i in order}
    replays = predict.sample(fold, seed)
    histories = {}
    for tag in INITIAL:
        k = plan.TRAJECTORIES.index(tag)
        histories[tag] = reconstruct(
            tag, access, None if tag == "blind" else keys, order, j, limit, previous["decisions"][k]
        )
    for tag in OFFERED:
        histories[tag] = play(tag, access, order, replays, j, limit, voter)
    if fitted is None:
        fitted = pooled(
            {i: access[i].part(slice(16)) for i in order},
            {i: keys[i][:16] for i in order},
            order,
            plan.CHECKS,
            limit,
        )
    reports = np.asarray(
        [[rec.row() for rec in histories[tag].records] for tag in OFFERED], dtype="uint8"
    )
    answers = evaluate(query, panel, order, histories, fitted)
    answers["decisions"] = reports
    return answers, fitted


def verify(a, previous, starting, run):
    _, _, j, panel, _ = run
    p = len(POLICIES)
    for name, shape in dict(
        panel=(p, 5, 2, 11, 48),
        direction=(p, 5, 11, 48),
        hybrid=(p, 2, 2, 11, 48),
        terminal=(p, 2, 44, 48),
        decisions=(len(OFFERED), 44, 10),
    ).items():
        arr = a[name]
        if (
            arr.shape != shape
            or arr.dtype != np.uint8
            or arr.max() > (16 if name == "decisions" else 1)
        ):
            raise ValueError("Malformed " + name)
    for k, tag in enumerate(INITIAL):
        orig = plan.TRAJECTORIES.index(tag)
        # Reproduce every scheduled display and the whole end state of old keys.
        if not (
            np.array_equal(previous["panel"][orig], a["panel"][k, :, j])
            and np.array_equal(previous["old"][orig, 2], a["terminal"][k, j])
            and np.array_equal(previous["old"][orig, 3], a["terminal"][k, 1 - j])
        ):
            raise ValueError("Inexact weight replay for " + tag)
    index = [plan.STUDY.index(i) for i in panel]
    start = starting[:, 0][:, index]
    if not np.all(a["panel"][:, 0] == start) or not np.all(
        a["panel"][POLICIES.index("isolate")] == start
    ):
        raise ValueError("Incorrect starting state or fork drift")
    if not np.all(a["direction"][:, 0] == starting[0, 1, index]):
        raise ValueError("Unexpected teacher choice")
    if not np.array_equal(a["direction"][-1, -1], a["direction"][-1, 0]):
        raise ValueError("A constant offset changed the teacher contrast")
    for tag, rows in zip(OFFERED, a["decisions"], strict=True):
        for t, row in enumerate(rows):
            proposal, actual, *z = map(int, row)
            if proposal not in range(3) or (t == 0 and any(z[i] for i in (2, 3, 6, 7))):
                raise ValueError("Impossible placement")
            if tag == "arithmetic" and proposal != int(
                np.argmax(predict.stream.Report(*z[:4]).scores())
            ):
                raise ValueError("Incorrect arithmetic")
            if (tag == "broadcast" and proposal != 1) or (tag == "isolate" and proposal != 2):
                raise ValueError("Fixed action changed")
            check = predict.stream.Report(*z[4:])
            if actual != (proposal if tag in ("broadcast", "isolate") else check.accept(proposal)):
                raise ValueError("Incorrect veto")


def location(record, signature, model, k, old, base):
    if record["index"].item() != k:
        raise ValueError("Wrong run")
    fingerprint = tasks.hashed([signature, model, k, seal.digest(old), seal.digest(base)])
    if record["stamp"].item() != fingerprint:
        raise ValueError("Original run changed")


def run_all(model, assets):
    from direct.run import atomic_npz

    signature = lock()
    source = scale if model == "large" else predict.engine(model)
    begin = time.monotonic()
    m = source.start(assets, "cuda")
    pace.throttle(m)
    voter = Voter(m)
    base = seal.load(model, 0)
    fingerprint = (
        large.fingerprint()
        if model == "large"
        else predict.fingerprint(model, "cuda", registration.check())
    )
    if base["stamp"].item() != fingerprint:
        raise ValueError("Source has changed since the primary run")
    if float(m.weight.double().norm()) != base["norm"].item():
        raise ValueError("Unexpected checkpoint")
    limit = 0.02 * base["norm"].item() / np.linalg.norm(voter.axis)
    practice, query = predict.bank(source, m)
    labels = {i: np.asarray(row) for i, row in enumerate(tasks.load("practice")) if i in plan.STUDY}
    fitted = None
    for k, run in enumerate(plan.runs(), 1):
        old = seal.load(model, k)
        if old["stamp"].item() != fingerprint:
            raise ValueError("Mixed original trajectories")
        if run[2] == 0:
            fitted = None
        where = archive(model, k)
        if where.exists():
            record = unpack(model, k)
        else:
            record, fitted = predict_one(run, practice, labels, query, limit, voter, old, fitted)
            record["stamp"] = np.asarray(
                tasks.hashed([signature, model, k, seal.digest(old), seal.digest(base)])
            )
            record["index"] = np.asarray(k)
            verify(record, old, base["controls"], run)
            atomic_npz(where, **record)
        location(record, signature, model, k, old, base)
        verify(record, old, base["controls"], run)
        m.restored()
        print(
            model,
            "paired replay",
            k,
            round(time.monotonic() - begin, 1),
            voter.features.cache_info(),
            flush=True,
        )


def build():
    result = dict(source=lock(), experiments={})
    fixed = [POLICIES.index(k) for k in ("broadcast", "isolate", *POOLED)]
    for model in MODELS:
        hashes = []
        base = seal.load(model, 0)
        for k, run in enumerate(plan.runs(), 1):
            record, old = unpack(model, k), seal.load(model, k)
            location(record, result["source"], model, k, old, base)
            verify(record, old, base["controls"], run)
            if not run[2]:
                first = record
            else:
                for field in ("direction", "hybrid", "panel", "terminal"):
                    if not np.array_equal(record[field][fixed], first[field][fixed]):
                        raise ValueError("Orientation-free fit changed with display")
            hashes.append(seal.digest(record))
        result["experiments"][model] = hashes
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "predict", "seal", "verify"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--commitment", type=Path, default=SEAL)
    a = p.parse_args()
    if a.stage == "register":
        with SPEC.open("xb") as f:
            f.write(specification())
        print(lock())
    elif a.stage == "predict":
        if not a.model:
            p.error("--model required for predict")
        run_all(a.model, a.assets)
    elif a.stage == "seal":
        record = tasks.serialize(build())
        with a.commitment.open("xb") as f:
            f.write(record)
        print(capture.sha(a.commitment))
    elif a.commitment.read_bytes() != tasks.serialize(build()):
        raise ValueError("Prediction fingerprint changed")
    else:
        print("Secondary predictions match")


if __name__ == "__main__":
    main()
