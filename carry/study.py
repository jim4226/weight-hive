"""Fit on old advice, freeze the coefficients, score the registered sessions."""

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
from direct.run import atomic_npz

from . import data, model, bench, outcome

ROOT = examples.ROOT
LOCK = ROOT / "results/carry/lock.json"
CACHE = Path("cache/carry")
PRIVATE = CACHE / "maps.npz"
DEST = Path("runs/carry/summary.json")
FILES = ("model.py", "runtime.py", "bench.py", "outcome.py", "data.py", "study.py", "design.md")
PREVIOUS = ("relay", "single", "metastep")
DOMAINS = ("readers", "bank")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    if bench.Memory.METHODS != outcome.METHODS:
        raise RuntimeError("Changed policies")
    prior = [f"results/{m}/{f}.json" for m in PREVIOUS for f in ("summary", "lock")]
    prior += [
        "results/speech/lock.json",
        "results/speech/order.json",
        "results/speech/summary.json",
        "perspective/speech_adapter.py",
        "forwarding/speech_study.py",
        "forwarding/learning.py",
        "metastep/online.py",
        "handoff/engine.py",
        "handoff/policy.py",
        "single/study.py",
        "handoff/examples.py",
    ]
    return dict(
        sources={name: digest(ROOT / "carry" / name) for name in FILES},
        references={f: digest(ROOT / f) for f in prior},
        methods=list(outcome.METHODS),
        effects=[list(x) for x in outcome.TESTS],
        periods=outcome.RATES,
        seed=outcome.SEED,
        draws=outcome.DRAWS,
        order=bench.NATIVE_SEED,
        ridge=model.PENALTY,
        horizon=32,
        threshold=engine.LIMIT,
        reused=True,
    )


def fingerprint(maps):
    return {
        k: sha256(np.asarray(val, dtype="<f8").tobytes()).hexdigest() for k, val in maps.items()
    }


def freeze():
    if PRIVATE.exists() or (CACHE / "lock.json").exists() or DEST.exists():
        raise FileExistsError("Already started")
    fits, report = {}, {}
    for domain in DOMAINS:
        z, s, k = data.training(domain)
        n = len(np.unique(k))
        fold = model.cross_fit(z, s, k, n)
        packed = bench.stack(fold)
        fits.update({domain + str(i): a for i, a in enumerate(packed)})
        report[domain] = dict(
            pairs=len(k),
            keys=n,
            retention=np.quantile(packed[2], [0, 0.5, 1]).tolist(),
            width=np.quantile(packed[3], [0, 0.5, 1]).tolist(),
        )
    CACHE.mkdir(parents=True, exist_ok=True)
    atomic_npz(PRIVATE, **fits)
    write(CACHE / "lock.json", dict(plan=protocol(), maps=fingerprint(fits), calibration=report))


def restore(lock):
    if lock["plan"] != protocol():
        raise RuntimeError("Code changed")
    with np.load(PRIVATE, allow_pickle=False) as archive:
        raw = {name: archive[name] for name in archive.files}
    if fingerprint(raw) != lock["maps"]:
        raise RuntimeError("Changed maps")
    return {
        name: [model.Map(*row) for row in zip(*(raw[name + str(h)] for h in range(4)), strict=True)]
        for name in DOMAINS
    }


def valid(row, ref):
    if row["n"] != ref["n"] or row["sessions"] != ref["sessions"]:
        raise ValueError("Changed group")
    for key in ("once", "live"):
        for new, old in zip(row[key], ref[key], strict=True):
            if abs(new[0] - old[0]) > 1e-5 or new[1:] != old[1:]:
                raise ValueError(f"Changed {key} reference")


def score():
    if DEST.exists():
        raise FileExistsError(DEST)
    raw = LOCK.read_bytes()
    maps = restore(json.loads(raw))
    groups = {}
    reports = {}
    with np.load(meta.PRIVATE, allow_pickle=False) as f:
        matrices = {m: f[m] for m in online.TYPES}
    if meta.identity(matrices) != json.loads(meta.PUBLIC.read_bytes())["matrices"]:
        raise RuntimeError("Changed earlier rule")
    records = json.loads((ROOT / "results/relay/summary.json").read_bytes())["groups"]
    for cohort in ("additional", "original"):
        if cohort == "additional":
            _, c = sample.verify()
            sig, ds, _ = sample.read(c)
            if sig != json.loads((ROOT / "results/single/summary.json").read_bytes())["features"]:
                raise ValueError("Wrong sample")
            orders = sample.orders(ds.readers)
        else:
            ds = examples.read("test")
            orders = engine.orders(ds.readers, engine.TEST_SEED)
        d = data.readers(ds)
        packed = bench.stack(maps["readers"])
        batches = {k: [] for k in outcome.RATES}
        for j, order in enumerate(orders):
            for name, period in outcome.RATES.items():
                row = bench.group(order, d, packed, matrices["dense"], period)
                valid(row, records[cohort][name][j])
                batches[name].append(row)
            print(cohort, j + 1, flush=True)
        groups[cohort] = batches
        reports[cohort] = {m: outcome.stats(rows) for m, rows in batches.items()}

    for domain, control in (("readers", (14299, 16289)), ("bank", (2257, 2332))):
        trial = d if domain == "readers" else data.bank("hold")
        measured = outcome.pool_keys(bench.direct(trial, maps[domain]))
        counts = tuple(sum(r[k][0] for r in measured) for k in ("shared", "live"))
        if counts != control:
            raise ValueError(f"Prior totals changed for {domain}: {counts}")
        groups[domain] = measured
        reports[domain] = outcome.stats(measured, direct=True)
    if LOCK.read_bytes() != raw or protocol() != json.loads(raw)["plan"]:
        raise RuntimeError("Design changed")
    write(DEST, dict(lock=digest(LOCK), groups=groups, summary=reports))
    print(DEST.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "score"))
    if p.parse_args().action == "freeze":
        freeze()
    else:
        score()
