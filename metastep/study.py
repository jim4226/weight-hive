"""Fit a temporary weight update on past sessions, then replay the locked test."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from handoff import engine, examples
from handoff import study as prior

from . import fit, online, outcome

ROOT = examples.ROOT
CACHE = Path("cache/metastep")
PRIVATE = CACHE / "matrices.npz"
PUBLIC = ROOT / "results/metastep/lock.json"
RESULT = Path("runs/metastep/summary.json")
FILES = ("study.py", "fit.py", "online.py", "outcome.py", "design.md")


def plan():
    previous = json.loads(prior.LOCK.read_bytes())
    if prior.signature() != previous["inputs"] or online.METHODS != outcome.METHODS:
        raise ValueError("Inconsistent prior record")
    return dict(
        files={f: sha256((ROOT / "metastep" / f).read_bytes()).hexdigest() for f in FILES},
        session=sha256(prior.LOCK.read_bytes()).hexdigest(),
        baseline=sha256(prior.LOCK.with_name("summary.json").read_bytes()).hexdigest(),
        seed=fit.SEED,
        intervals=outcome.SEED,
        draws=outcome.DRAWS,
        initial=previous["selection"]["rate"],
        steps=list(fit.CHECKPOINTS),
        optimizer="Adam",
        lr=fit.LR,
        methods=online.METHODS,
        history_rows=112449,
        reused=True,
    )


def identity(m):
    # Keep private archives local, pin little-endian doubles independent of ZIP timestamps.
    return {name: sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest() for name, x in m.items()}


def freeze():
    import torch

    if PRIVATE.exists() or RESULT.exists() or (CACHE / "lock.json").exists():
        raise FileExistsError("Need a fresh register")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    fixed = plan()
    train = fit.training_set()
    valid = examples.read("tune")
    start = fixed["initial"]
    mats = {"fixed": np.eye(28) * start}
    archive = json.loads(prior.LOCK.read_bytes())["selection"]
    loss = archive["fresh_loss"][list(engine.STRENGTHS).index(start)]
    scores = {}
    valid_order = np.vstack(list(engine.orders(valid.readers, engine.CAL_SEED)))
    for style in fit.RATES:
        mats[style], scores[style] = fit.fit(train, valid, start, style)
        record = scores[style]
        check, _ = fit.trajectory(valid.common, valid.labels, valid_order, mats[style], 1)
        if (
            abs(record["loss"][0] - loss) > 1e-9
            or abs(min(record["loss"]) - check / len(valid.labels)) > 1e-9
        ):
            raise RuntimeError("Validation replay differs")
    mats["diagonal_part"] = np.diag(np.diag(mats["dense"]))
    if plan() != fixed:
        raise RuntimeError("Registration changed during fit")
    atomic_npz(PRIVATE, **mats)
    prior.write(
        CACHE / "lock.json",
        dict(
            inputs=fixed, validation=scores, matrices=identity(mats), torch=str(torch.__version__)
        ),
    )


def score():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    raw = PUBLIC.read_bytes()
    record = json.loads(raw)
    if plan() != record["inputs"]:
        raise ValueError("Check registration")
    with np.load(PRIVATE, allow_pickle=False) as arrays:
        m = {k: arrays[k] for k in online.TYPES}
    if identity(m) != record["matrices"]:
        raise ValueError("Mismatched matrices")
    aux = json.loads(prior.LOCK.with_name("summary.json").read_bytes())
    test = examples.read("test")
    groups = {k: [] for k in engine.FEEDBACK}
    for i, order in enumerate(engine.orders(test.readers, engine.TEST_SEED)):
        for key, period in engine.FEEDBACK.items():
            row = online.measure(order, test, m, period)
            old = aux["groups"][key][i]
            if row["n"] != old["judgments"]:
                raise ValueError("Unmatched group")
            for method in ("fresh", "guard"):
                for arm, tag in enumerate(("right", "wrong")):
                    previous = [v[tag][method] for v in old["stages"].values()]
                    loss, hits, calls = row[method + "_fixed"][arm]
                    if (
                        abs(loss - sum(t[0] for t in previous)) > 1e-5
                        or hits != sum(t[1] for t in previous)
                        or calls != sum(t[4] for t in previous)
                    ):
                        raise ValueError("Old rule changed")
            groups[key].append(row)
        print(i + 1, "/", engine.COHORTS, "groups", flush=True)
    totals = {k: outcome.summary(rows) for k, rows in groups.items()}
    if raw != PUBLIC.read_bytes() or plan() != record["inputs"]:
        raise ValueError("Provenance changed")
    prior.write(RESULT, dict(lock=sha256(raw).hexdigest(), groups=groups, summary=totals))
    print(totals["every"]["effects"]["fresh_dense_over_fresh_fixed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    (freeze if cli.parse_args().stage == "freeze" else score)()
