"""Run the local cost comparison. The toy run needs only NumPy and a C++17 compiler."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from carry import model
from carry.bench import NATIVE_SEED
from carry.runtime import Memory
from handoff.policy import softmax

MODES = ("live", "carry", "gate", "margin")
SOURCE = Path(__file__).with_name("time.cpp")
FLAGS = (
    "-std=c++17",
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-Wall",
    "-Wextra",
)
PRIOR = Path("results/carry/summary.json")
OUT = Path("runs/dispatch/summary.json")
FILES = (
    "dispatch/run.py",
    "dispatch/time.cpp",
    "dispatch/design.md",
    "results/carry/summary.json",
    "results/carry/lock.json",
)


@dataclass
class Inputs:
    z: np.ndarray
    key: np.ndarray
    y: np.ndarray
    scores: np.ndarray
    aux: np.ndarray
    offsets: np.ndarray
    bank: np.ndarray


def gap(z):
    pair = np.partition(z, -2, axis=1)[:, -2:]
    return pair[:, 1] - pair[:, 0]


def limits(z, scores, keys, n_keys):
    """Largest shared margin that failed to predict a specialist choice on OTHER keys."""
    if set(np.unique(keys)) != set(range(n_keys)) or scores.shape != z.shape:
        raise ValueError("All keys and matching pairs required")
    margins = gap(z)
    changed = z.argmax(1) != scores.argmax(1)
    if not (np.isfinite(margins).all() and np.isfinite(scores).all()):
        raise ValueError("Nonfinite scores")
    return np.asarray([np.max(margins[changed & (keys != i)], initial=-1.0) for i in range(n_keys)])


def toy():
    rng = np.random.default_rng(91029)
    bank = rng.normal(size=(4, 8, 4)) * 0.16

    def sample(n):
        z = rng.normal(size=(n, 4))
        keys = np.arange(n) % 4
        x = rng.normal(size=(n, 8))
        scores = z + np.einsum("ni,nij->nj", x, bank[keys])
        return Inputs(z, keys, rng.integers(4, size=n), scores, x, np.zeros((4, 4)), bank)

    history = sample(256)
    args = history.z, history.scores, history.key, 4
    return sample(512), model.cross_fit(*args), limits(*args)


def readers():
    from handoff import examples

    ds = examples.read("test")
    keys = ds.readers
    q = ds.common + ds.offsets[keys]
    scores = q + np.einsum("ni,nij->nj", softmax(q), ds.tools[keys])
    return Inputs(ds.common, keys, ds.labels, scores, np.empty(0), ds.offsets, ds.tools)


def bank():
    from carry import data
    from perspective import speech_adapter as old

    d = data.bank("hold")
    cache = Path("cache/speech")
    with np.load(cache / old.STATE, allow_pickle=False) as archive:
        updates = archive["updates"]
    _, _, parts, _, _, coords, _ = old.inputs(Path("cache/minds"), cache)
    rows = parts["hold"]
    x = old.as_batch(coords, old.load(cache, "hold", rows), rows, 14, labels=False).z
    scores = d.advice(np.arange(len(d.z)), d.key)
    return Inputs(d.z, d.key, d.y, scores, x, np.zeros((14, 14)), updates)


def reference(d, maps, thresholds):
    """Compute the expected labels and call bits, outside the timed binary."""
    n, k = d.z.shape
    expected = np.full((len(MODES), n), -1, dtype="<i4")
    order = []
    restart = []
    rng = np.random.default_rng(NATIVE_SEED)
    expected[0] = d.scores.argmax(1) + k
    expected[3] = np.where(gap(d.z) <= thresholds[d.key], expected[0], d.z.argmax(1))
    for key, prior in enumerate(maps):
        idx = rng.permutation(np.flatnonzero(d.key == key))
        seq = np.pad(idx, (0, (-len(idx)) % 32), constant_values=-1).reshape(-1, 32)
        order.extend(idx.tolist())
        restart.extend((np.arange(len(idx)) % 32 == 0).tolist())
        for m in (1, 2):
            a = Memory(len(seq), k, MODES[m])
            for part in seq.T:
                active = np.flatnonzero(part >= 0)
                if not len(active):
                    continue
                ids = part[active]
                z = d.z[ids]
                prediction, called = a.score(
                    active,
                    z,
                    prior.predict(z),
                    np.full(len(z), prior.rho),
                    np.full(len(z), prior.width),
                    lambda rows: d.scores[part[rows]],
                )
                expected[m, ids] = prediction.argmax(1)
                expected[m, part[called]] += k
    if len(order) != n or np.any(expected < 0) or np.any(expected >= 2 * k):
        raise RuntimeError("Incomplete decisions")
    return np.asarray(order), np.asarray(restart, dtype="u1"), expected


def payload(d, maps, thresholds, order, restart, expected):
    n, k = d.z.shape
    size = len(maps)
    width = d.bank.shape[1]
    reader = (n, size, k, width) == (32710, 67, 28, 28)
    if (
        (n, size, k, width) not in ((32710, 67, 28, 28), (2658, 14, 14, 1024), (512, 4, 4, 8))
        or d.offsets.shape != (size, k)
        or d.bank.shape != (size, width, k)
        or d.aux.shape != ((0,) if reader else (n, width))
        or not np.array_equal(np.sort(order), np.arange(n))
        or restart.shape != (n,)
        or expected.shape != (4, n)
        or d.key.shape != (n,)
        or (d.key < 0).any()
        or (d.key >= size).any()
    ):
        raise ValueError("Mismatched inputs")
    parts = [np.asarray([n, size, k, width], dtype="<i4").tobytes()]
    for arr in (
        d.z[order],
        d.aux if reader else d.aux[order],
        d.offsets,
        d.bank,
        np.stack([p.weights for p in maps]),
        np.stack([p.bias for p in maps]),
        np.array([[p.rho, p.width, t] for p, t in zip(maps, thresholds, strict=True)]),
    ):
        if not np.isfinite(arr).all():
            raise ValueError("Invalid features")
        parts.append(np.asarray(arr, dtype="<f8").tobytes())
    parts.extend(
        (
            d.key[order].astype("u1").tobytes(),
            restart.astype("u1").tobytes(),
            expected[:, order].astype("<i4").tobytes(),
        )
    )
    return b"".join(parts)


def compile_binary(tmp):
    if sys.byteorder != "little":
        raise ValueError("Only little-endian targets supported")
    cc = shutil.which("g++")
    if not cc:
        raise RuntimeError("Please put g++ on PATH")
    exe = Path(tmp) / ("time.exe" if os.name == "nt" else "time")
    subprocess.run([cc, *FLAGS, str(SOURCE), "-o", str(exe)], check=True)
    version = subprocess.check_output([cc, "-dumpfullversion"], text=True).strip()
    return exe, version


def measure(exe, name, d, maps, thresholds):
    order, restart, expected = reference(d, maps, thresholds)
    k = d.z.shape[1]
    answers = expected % k
    methods = {}
    for i, mode in enumerate(MODES):
        methods[mode] = dict(
            correct=int(np.sum(answers[i] == d.y)),
            calls=int(np.sum(expected[i] >= k)),
            different=int(np.sum(answers[i] != answers[0])),
        )
    if name != "toy":
        ref = json.loads(PRIOR.read_bytes())["summary"][name]
        if ref["n"] != len(d.z) or ref["sessions"] != sum(restart.tolist()):
            raise RuntimeError("Sessions differ from reference")
        for mode in MODES[:3]:
            for metric, v in methods[mode].items():
                if v != ref["methods"][mode][metric]:
                    raise RuntimeError(f"Drift from original {name} {mode} {metric}")
    # The C++ process receives no labels. It recomputes each specialist only on demand.
    buf = payload(d, maps, thresholds, order, restart, expected)
    times = subprocess.check_output([str(exe)], input=buf)
    rounds = [[int(c) for c in row.split()] for row in times.splitlines()]
    if len(rounds) != 16 or any(len(r) != 4 or min(r) <= 0 for r in rounds):
        raise RuntimeError("Invalid measurement")
    print(
        name,
        len(d.z),
        methods,
        "median ns per request",
        np.round(np.median(rounds, axis=0) / len(d.z), 2),
        flush=True,
    )
    return dict(n=len(d.z), sessions=sum(restart.tolist()), methods=methods, elapsed_ns=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("toy", "measure"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe, version = compile_binary(tmp)
        if args.command == "toy":
            measure(exe, "toy", *toy())
            return
        from carry import data, study
        from handoff.study import write

        if OUT.exists():
            raise FileExistsError(OUT)
        maps = study.restore(json.loads(study.LOCK.read_bytes()))
        report = dict(
            files={f: sha256(Path(f).read_bytes()).hexdigest() for f in FILES},
            system=platform.system(),
            machine=platform.machine(),
            gcc=version,
            flags=list(FLAGS),
            modes=list(MODES),
            results={},
        )
        for name, get_inputs in (("readers", readers), ("bank", bank)):
            thresholds = limits(*data.training(name), len(maps[name]))
            report["results"][name] = measure(exe, name, get_inputs(), maps[name], thresholds)
        write(OUT, report)


if __name__ == "__main__":
    main()
