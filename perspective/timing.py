"""Compare top-label dispatch costs in one CPU thread. See timing.md."""

from __future__ import annotations

import json
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np

from hive.intent_data import digest
from scope.study import write_new
from . import capture, data, model, study
from .margins import Gate, STRATEGIES
from .certify import always

BENCH = Path(__file__).with_name("bench.cpp")
MODES = ("blind", "table", "enabled", "plain", "tight", *STRATEGIES)
PASSES = 16
SHUFFLE = 934_092
FLAGS = ("-O3", "-std=c++17", "-march=native", "-fno-fast-math", "-ffp-contract=off")


def prepare(blind, readers, state):
    """Return packed input, calls and labels. All score checks happen outside the timer."""
    n, m = len(readers), len(state["bias"])
    if (
        not np.little_endian
        or not 0 < n <= 100_000
        or not 0 < m <= 255
        or readers.ndim != 1
        or readers.dtype.kind not in "iu"
        or readers.min() < 0
        or readers.max() >= m
        or blind.shape != (n, 28)
        or state["bias"].shape != (m, 28)
        or state["enabled"].shape != (m,)
        or state["enabled"].dtype.kind != "b"
        or state["bank"].shape != (m, 28, 28)
        or state["bounds"].shape != state["bank"].shape
        or not np.array_equal(model.make_bounds(state["bank"]), state["bounds"])
    ):
        raise ValueError("Need valid 28-way assignments on a little-endian machine")
    blind = blind.astype(float)
    active = state["enabled"][readers]
    a = blind + state["bias"][readers]
    default = a.argmax(1)
    full = always(a, readers, state["bank"]).argmax(1)
    target = np.where(active, full, default)
    calls = dict(blind=np.zeros(n, bool), table=np.zeros(n, bool), enabled=active)
    labels = dict(blind=blind.argmax(1), table=default, enabled=target)
    for mode in ("plain", "tight"):
        labels[mode], calls[mode] = model.decide(blind, readers, state, tighten=(mode == "tight"))
    start = perf_counter_ns()
    gate = Gate.compile(state["bank"])
    setup = perf_counter_ns() - start
    for mode in STRATEGIES:
        labels[mode], calls[mode] = default.copy(), np.zeros(n, bool)
        if active.any():
            labels[mode][active], calls[mode][active] = gate.predict(
                a[active], readers[active], mode=mode
            )
    for mode in MODES[3:]:
        if (
            not np.array_equal(labels[mode], target)
            or np.any(calls[mode] & ~active)
            or np.any((default != target) & ~calls[mode])
        ):
            raise ArithmeticError("Incorrect reference label or invalid skip")
    if not np.array_equal(calls["cascade"], calls["leader"] & calls["gap"]):
        raise ArithmeticError("Cascade decision changed")
    reference = np.stack([labels[k] + calls[k] * 128 for k in MODES]).astype("u1")
    stream = [
        np.asarray([n, m], dtype="<u4"),
        blind.astype("<f8"),
        readers.astype("u1"),
        state["bias"].astype("<f8"),
        state["enabled"].astype("u1"),
        gate.bank,
        state["bounds"].astype("<f8"),
        gate.leader,
        gate.gap,
        gate.scale,
        reference,
    ]
    return b"".join(v.tobytes() for v in stream), calls, labels, setup


def build(folder, compiler="g++"):
    program = shutil.which(compiler)
    if not program:
        raise RuntimeError("Supply a C++17 compiler supporting the indicated options")
    version = subprocess.run(
        [program, "-dumpfullversion", "-dumpversion"], check=True, capture_output=True, text=True, timeout=20
    ).stdout.strip()
    exe = folder / "reader_bench.exe"
    subprocess.run([program, *FLAGS, str(BENCH), "-o", str(exe)], check=True, timeout=180)
    return exe, dict(name=Path(program).name, version=version, flags=FLAGS)


def measure(exe, packed):
    result = subprocess.run([str(exe)], input=packed, capture_output=True, timeout=180, check=True)
    times = np.asarray(
        [[int(x) for x in line.split()] for line in result.stdout.decode().splitlines()]
    )
    if times.shape != (len(MODES), PASSES) or (times <= 0).any():
        raise ValueError("Invalid native replay timings")
    return dict(zip(MODES, times.tolist()))


def run(args):
    if args.out.exists():
        raise FileExistsError("Choose a fresh destination")
    summary = json.loads(args.scores.read_bytes())
    _, _, parts = data.load(args.root)
    record, state = study.validate_lock(args.lock, args.cache, parts)
    raw, signature = capture.read(args.cache, "test", parts["test"])
    if summary["features"] != signature or summary["lock"] != digest(args.lock):
        raise ValueError("Unexpected samples or choices")
    r, reader = study.participant_indices(parts["test"])
    n = len(r)
    x, z = model.Encoding.restore(state).features(raw)
    shared = model.classify(x, state["initial"])
    if record["installed"]:
        shared += z @ state["patch"]
    policy = study.arrays(state, "main_")
    order = np.random.default_rng(SHUFFLE).permutation(n)
    packed, calls, labels, setup = prepare(shared[r[order]], reader[order], policy)
    for key, expected in [("enabled", "eligible"), ("plain", "plain"), ("tight", "tight")]:
        if calls[key].sum() != summary["calls"][expected]["total"]:
            raise ArithmeticError("Reference call count changed")
    changed = int((labels["table"] != labels["enabled"]).sum())
    if changed != summary["comparisons"]["enabled_minus_table"]["different"]:
        raise ArithmeticError("Different effect of the specialist")
    with tempfile.TemporaryDirectory() as path:
        exe, compiler = build(Path(path), args.compiler)
        ns = measure(exe, packed)
    per_call = {k: float(np.median(t)) / n for k, t in ns.items()}
    measurement = dict(
        lock=digest(args.lock),
        scores=digest(args.scores),
        code={k: digest(BENCH.with_name(k)) for k in ("bench.cpp", "timing.py", "margins.py")},
        compiler=compiler,
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        seed=SHUFFLE,
        warmups=2,
        passes=PASSES,
        rows=n,
        compile_gate_ns=setup,
        changed=changed,
        disagreements=0,
        calls={k: int(v.sum()) for k, v in calls.items()},
        elapsed_ns=ns,
        median_ns_per_row=per_call,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, measurement)
    print("Shared model forward and initial classification excluded")
    for k in MODES:
        print(k, measurement["calls"][k], round(per_call[k], 2), "ns/decision")


if __name__ == "__main__":
    cli = study.parser()
    cli.add_argument("--scores", type=Path, default=Path("runs/reader/summary.json"))
    cli.add_argument("--out", type=Path, default=Path("runs/reader/timing.json"))
    cli.add_argument("--compiler", default="g++")
    run(cli.parse_args())
