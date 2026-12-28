"""Query one of our local specialists, then reuse a score correction in the same session."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from handoff import engine, examples
from handoff.study import write
from metastep import online
from metastep import study as meta
from single import study as sample

from . import outcome
from .controller import Relay

ROOT = examples.ROOT
LOCK = ROOT / "results/relay/lock.json"
DEST = Path("runs/relay/summary.json")
FILES = ("controller.py", "outcome.py", "study.py", "design.md")
PLANS = {
    "live": (None, "copy"),
    "once": (1, "copy"),
    "repeat": (1, "repeat"),
    "drop": (1, "drop"),
    "four": (4, "copy"),
    "disagree": (4, "disagree"),
    "simple": (1, "copy"),
}


def fingerprint(f):
    return sha256(f.read_bytes()).hexdigest()


def plan():
    return dict(
        methods=list(outcome.METHODS),
        plans={n: list(p) for n, p in PLANS.items()},
        effects=[list(p) for p in outcome.PAIRS],
        schedule=outcome.SCHEDULES,
        draws=outcome.DRAWS,
        seed=outcome.SEED,
        cut=engine.LIMIT,
        margins=outcome.MARGINS,
        files={f: fingerprint(ROOT / "relay" / f) for f in FILES},
        prior={
            p: fingerprint(ROOT / p)
            for p in (
                "handoff/policy.py",
                "handoff/examples.py",
                "handoff/engine.py",
                "single/study.py",
                "metastep/study.py",
                "results/metastep/lock.json",
                "results/metastep/summary.json",
                "results/single/lock.json",
                "results/single/summary.json",
            )
        },
        readers=67,
        labels=28,
        reused=True,
    )


def score_group(order, data, rule, period):
    """The model never receives the assignment flag or the reader ID."""
    k, classes = data.offsets.shape
    batch = len(order) * k
    options = {
        name: Relay(
            batch,
            classes,
            cap=cap,
            mode=mode,
            threshold=engine.LIMIT,
            rule=None if name == "simple" else rule,
        )
        for name, (cap, mode) in PLANS.items()
    }
    sums = {m: np.zeros((2, 3)) for m in outcome.METHODS}
    requests = {m: 0 for m in PLANS}
    for t, part in enumerate(order.T, 1):
        ids = np.maximum(part, 0)
        valid = np.repeat(part >= 0, k)
        labels = np.repeat(data.labels[ids], k)
        supplied = np.tile(np.arange(k), len(part))
        right = np.repeat(data.readers[ids], k) == supplied
        arms = (valid & right, valid & ~right)
        common = np.repeat(data.common[ids], k, axis=0)
        revealed = np.where(valid & (period > 0 and t % period == 0), labels, -1)

        def record(name, probs, called):
            hits = probs.argmax(1) == labels
            loss = -np.log(probs[np.arange(batch), labels])
            for a, mask in enumerate(arms):
                sums[name][a] += (loss[mask].sum(), hits[mask].sum(), called[mask].sum())

        for name, learner in options.items():

            def fetch(rows):
                # Only materialize the selected specialist rows in this arm.
                if not valid[rows].all():
                    raise RuntimeError("Called on a padded row")
                requests[name] += len(rows)
                offered = supplied[rows]
                table = common[rows] + data.offsets[offered]
                return table + np.einsum("ni,nij->nj", engine.softmax(table), data.tools[offered])

            probs = learner.predict(common, fetch, active=valid)
            record(name, probs, learner.called)
            if name == "live":
                record("local", learner.pending[1], np.zeros(batch, dtype=bool))
            learner.observe(revealed)

    group = dict(n=int((order >= 0).sum()), sessions=len(order))
    for key, raw in sums.items():
        if key in requests and (
            requests[key] != raw[:, 2].sum() or options[key].calls.sum() != requests[key]
        ):
            raise RuntimeError("Call accounting")
        group[key] = [[float(a), int(b), int(c)] for a, b, c in raw]
    return group


def check_baselines(part, mode, index, row):
    if mode == "silent":
        return
    old = part["groups"][mode][index]
    if row["n"] != old["n"]:
        raise RuntimeError("Sample mismatch")
    for key, ref in (("live", "guard_dense"), ("local", "fresh_dense")):
        for actual, prior in zip(row[key], old[ref], strict=True):
            if actual[1:] != prior[1:] or abs(actual[0] - prior[0]) > 1e-6:
                raise RuntimeError(f"Failed to reproduce {ref} in group {index}")


def score():
    cfg = LOCK.read_bytes()
    if plan() != json.loads(cfg) or DEST.exists():
        raise ValueError("Check the registration and output directory")
    with np.load(meta.PRIVATE, allow_pickle=False) as f:
        matrices = {k: f[k] for k in online.TYPES}
    if meta.identity(matrices) != json.loads(meta.PUBLIC.read_bytes())["matrices"]:
        raise RuntimeError("Different learned rule")
    rule = matrices["dense"]
    groups, summary = {}, {}
    for dataset, previous in (("additional", "single"), ("original", "metastep")):
        ref = json.loads((ROOT / "results" / previous / "summary.json").read_bytes())
        if dataset == "additional":
            _, comments = sample.verify()
            sig, data, _ = sample.read(comments)
            if sig != ref["features"]:
                raise RuntimeError("New cohort features changed")
            orders = sample.orders(data.readers)
        else:
            data = examples.read("test")
            orders = engine.orders(data.readers, engine.TEST_SEED)
        sets = {key: [] for key in outcome.SCHEDULES}
        for i, order in enumerate(orders):
            for mode, period in outcome.SCHEDULES.items():
                row = score_group(order, data, rule, period)
                check_baselines(ref, mode, i, row)
                sets[mode].append(row)
            print(dataset, i + 1, flush=True)
        groups[dataset] = sets
        summary[dataset] = {k: outcome.report(v) for k, v in sets.items()}
    if LOCK.read_bytes() != cfg or plan() != json.loads(cfg):
        raise ValueError("Design changed during scoring")
    write(DEST, dict(lock=sha256(cfg).hexdigest(), groups=groups, summary=summary))
    print(DEST, fingerprint(DEST), DEST.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "score"])
    if p.parse_args().action == "freeze":
        write(Path("cache/relay/lock.json"), plan())
    else:
        score()
