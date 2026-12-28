"""Compare the archived three-score shortcut with interval checks on a single CPU."""

from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from perspective import runner
from perspective.certify import always, make_bounds
from . import guard

MODES = ("live", "top3", "bucket", "tight")
FILES = (
    "interval/guard.py",
    "interval/run.py",
    "interval/check.cpp",
    "interval/design.md",
    "perspective/runner.py",
    "perspective/next.cpp",
    "perspective/bench.cpp",
    "perspective/certify.py",
    "perspective/margins.py",
    "results/reader/speed.json",
    "results/dispatch/summary.json",
    "results/single/summary.json",
)
OUT = Path("runs/interval/summary.json")
ROOT = Path(__file__).resolve().parents[1]
FLAGS = (
    "-std=c++17",
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-Wall",
    "-Wextra",
)
SEED = 934092


def original():
    from perspective import data, study, capture, model

    _, _, parts = data.load(Path("cache/perspective"))
    cache = Path("cache/reader")
    record, params = study.validate_lock(Path("results/reader/lock.json"), cache, parts)
    raw, sig = capture.read(cache, "test", parts["test"])
    if sig != json.loads(Path("results/reader/summary.json").read_bytes())["features"]:
        raise RuntimeError("Different feature rows")
    rows, ids = study.participant_indices(parts["test"])
    x, z = model.Encoding.restore(params).features(raw)
    shared = model.classify(x, params["initial"])
    if record["installed"]:
        shared += z @ params["patch"]
    state = study.arrays(params, "main_")
    return shared[rows], ids, state["bias"], state["bank"], state["enabled"]


def refit(additional):
    if additional:
        from single import study

        _, comments = study.verify()
        sig, d, _ = study.read(comments)
        if sig != json.loads(Path("results/single/summary.json").read_bytes())["features"]:
            raise RuntimeError("Wrong additional comments")
    else:
        from handoff import examples

        d = examples.read("test")
    return d.common, d.readers, d.offsets, d.tools, np.ones(len(d.tools), bool)


def toy():
    rng = np.random.default_rng(91041)
    n, m = 1408, 6
    return (
        rng.normal(size=(n, 28)),
        np.arange(n) % m,
        rng.normal(size=(m, 28)) * 0.24,
        rng.normal(size=(m, 28, 28)) * 0.72,
        np.arange(m) != 1,
    )


def prepare(raw, ids, bias, bank, enabled):
    if (
        sys.byteorder != "little"
        or raw.shape != (len(ids), 28)
        or bias.shape != (len(bank), 28)
        or not 0 < len(bank) <= 255
    ):
        raise ValueError("Invalid input size or endianness")
    n, m = len(raw), len(bank)
    order = np.random.default_rng(SEED).permutation(n)
    raw, ids = raw[order], ids[order]
    gate = guard.Gate.compile(bank)
    active = enabled[ids]
    a = raw + bias[ids]
    leader = a.argmax(1)
    target = np.where(active, always(a, ids, bank).argmax(1), leader)
    changed = target != leader
    masks = [active, runner.calls(gate, a, ids, enabled)]
    pairs = []
    for tight in (False, True):
        flags, c = guard.calls(gate, a, ids, enabled, tight=tight)
        masks.append(flags)
        pairs.append(c)
    if (masks[3] & ~masks[2]).any():
        raise ValueError("Tight bound used more calls than intervals")
    for flags in masks:
        if (flags & ~active).any() or (changed & ~flags).any():
            raise ArithmeticError("Invalid call or unsafe skip")
    packed = np.array([target + 128 * flags for flags in masks], dtype=np.uint8)
    parts = [
        np.asarray([n, m], dtype="<u4"),
        raw.astype("<f8"),
        ids.astype("u1"),
        bias.astype("<f8"),
        enabled.astype("u1"),
        gate.bank,
        make_bounds(bank),
        gate.leader,
        gate.gap,
        gate.scale,
        packed,
        np.asarray(pairs, dtype="u1"),
    ]
    report = dict(
        n=n,
        heads=m,
        changed=int(changed.sum()),
        disagreements=0,
        calls={mode: int(mask.sum()) for mode, mask in zip(MODES, masks, strict=True)},
        partial_pairs={mode: int(v.sum()) for mode, v in zip(MODES[2:], pairs, strict=True)},
        screened={mode: int((v > 0).sum()) for mode, v in zip(MODES[2:], pairs, strict=True)},
    )
    return report, b"".join(t.tobytes() for t in parts)


def build(tmp):
    cc = shutil.which("g++")
    if not cc:
        raise RuntimeError("Please put g++ on PATH")
    # Reuse the archived implementations verbatim, without their command-line driver.
    old = ROOT / "perspective"
    source = (old / "next.cpp").read_text(encoding="utf8")
    prefix, marker, _ = source.partition("void compare() {")
    if not marker or prefix.count("void top_three(") != 1:
        raise ValueError("Baseline changed")
    (Path(tmp) / "baseline.hpp").write_text(prefix + "}\n", encoding="utf8")
    exe = Path(tmp) / ("interval.exe" if os.name == "nt" else "interval")
    subprocess.run(
        [
            cc,
            *FLAGS,
            "-I",
            str(tmp),
            "-I",
            str(old),
            str(ROOT / "interval/check.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    version = subprocess.check_output([cc, "-dumpfullversion"], text=True).strip()
    return exe, version


def bench(exe, name, inputs):
    report, buf = prepare(*inputs)
    if name == "original":
        base = json.loads((ROOT / "results/reader/speed.json").read_bytes())
        if any(
            (
                base["calls"]["enabled"] != report["calls"]["live"],
                base["calls"]["runner"] != report["calls"]["top3"],
                base["label_changes"] != report["changed"],
                base["rows"] != report["n"],
            )
        ):
            raise ValueError("Could not reproduce original decisions")
    if (
        name in ("refit", "additional")
        and report["n"] != {"refit": 32710, "additional": 4952}[name]
    ):
        raise ValueError("Changed sample")
    raw = subprocess.check_output([str(exe)], input=buf, timeout=300)
    rows = [[int(v) for v in line.split()] for line in raw.splitlines()]
    if len(rows) != 16 or any(len(r) != 4 or min(r) <= 0 for r in rows):
        raise RuntimeError("Unexpected times")
    print(
        name, report, "ns/request", np.round(np.median(rows, axis=0) / report["n"], 1), flush=True
    )
    return dict(**report, elapsed_ns=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("toy", "measure"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe, version = build(tmp)
        if args.command == "toy":
            bench(exe, "toy", toy())
            return
        if OUT.exists():
            raise FileExistsError(OUT)
        from handoff.study import write

        report = dict(
            files={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES},
            modes=list(MODES),
            seed=SEED,
            system=platform.system(),
            gcc=version,
            flags=list(FLAGS),
            results={},
        )
        report["results"]["original"] = bench(exe, "original", original())
        for name in ("refit", "additional"):
            report["results"][name] = bench(exe, name, refit(name == "additional"))
        write(OUT, report)


if __name__ == "__main__":
    main()
