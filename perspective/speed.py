"""Check a tighter bound and time its implementation next to the earlier methods."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from hive.intent_data import digest
from scope.study import write_new
from . import capture, data, model, study, timing, runner

FILES = ("runner.py", "runner.md", "next.cpp", "speed.py", "bench.cpp", "timing.py", "margins.py")
MODES = ("table", "enabled", "cascade", "runner")
HERE = Path(__file__).parent
SEED = timing.SHUFFLE


def packed(blind, readers, policy):
    stream, masks, labels, _ = timing.prepare(blind, readers, policy)
    a = blind + policy["bias"][readers]
    gate = runner.compile_bank(policy["bank"])
    mask = runner.calls(gate, a, readers, policy["enabled"])
    expected = labels["enabled"]
    if np.any(mask & ~masks["cascade"]) or np.any(~mask & (labels["table"] != expected)):
        raise ArithmeticError("Not a refinement of the previous skip check")
    output = (expected + mask * 128).astype("u1")
    flags = dict(**masks, runner=mask)
    counts = {k: int(flags[k].sum()) for k in MODES}
    changed = int((labels["table"] != expected).sum())
    return stream + output.tobytes(), counts, changed


def timed(stream, compiler):
    program = shutil.which(compiler)
    if not program:
        raise ValueError("GCC required")
    version = subprocess.run(
        [program, "-dumpfullversion", "-dumpversion"],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()
    with TemporaryDirectory() as path:
        exe = Path(path) / "reader_next.exe"
        subprocess.run(
            [program, *timing.FLAGS, str(HERE / "next.cpp"), "-o", str(exe)],
            check=True,
            timeout=180,
        )
        result = subprocess.run([str(exe)], input=stream, capture_output=True, timeout=180)
        if result.returncode != 0:
            raise ValueError(result.stderr.decode(errors="replace")[:160])
    times = np.asarray([[int(x) for x in row.split()] for row in result.stdout.splitlines()])
    if times.shape != (len(MODES), timing.PASSES) or (times <= 0).any():
        raise ValueError("Bad clock output")
    return dict(zip(MODES, times.tolist())), version


def run(a):
    if a.out.exists():
        raise FileExistsError("Use a fresh path")
    base = json.loads(a.first.read_bytes())
    if base["lock"] != digest(a.lock) or base["seed"] != SEED:
        raise ValueError("Expected same configuration and rows")
    _, _, parts = data.load(a.root)
    record, state = study.validate_lock(a.lock, a.cache, parts)
    raw, signature = capture.read(a.cache, "test", parts["test"])
    if json.loads(a.first.with_name("summary.json").read_bytes())["features"] != signature:
        raise ValueError("Changed test inputs")
    rows, readers = study.participant_indices(parts["test"])
    x, z = model.Encoding.restore(state).features(raw)
    shared = model.classify(x, state["initial"])
    if record["installed"]:
        shared += z @ state["patch"]
    order = np.random.default_rng(SEED).permutation(len(rows))
    stream, calls, changed = packed(
        shared[rows[order]], readers[order], study.arrays(state, "main_")
    )
    if changed != base["changed"] or any(calls[k] != base["calls"][k] for k in MODES[:-1]):
        raise ValueError("Reference changed")
    ns, version = timed(stream, a.compiler)
    per = {k: float(np.median(v)) / len(rows) for k, v in ns.items()}
    measurement = dict(
        first=digest(a.first),
        code={k: digest(HERE / k) for k in FILES},
        compiler=version,
        flags=timing.FLAGS,
        seed=SEED,
        rows=len(rows),
        calls=calls,
        label_changes=changed,
        disagreements=0,
        elapsed_ns=ns,
        median_ns_per_row=per,
        half_calls=2 * calls["runner"] <= calls["enabled"],
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(a.out, measurement)
    print(calls, per, changed)


if __name__ == "__main__":
    p = study.parser()
    p.add_argument("--first", type=Path, default=Path("results/reader/timing.json"))
    p.add_argument("--compiler", default="g++")
    p.add_argument("--out", type=Path, default=Path("runs/reader/speed.json"))
    run(p.parse_args())
