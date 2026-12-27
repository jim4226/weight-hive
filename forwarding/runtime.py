"""Measure CPU classification from cached Qwen activations on the 612-family reserve."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import sysconfig
from time import perf_counter_ns

# Apply before importing NumPy, only in the standalone benchmark process.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from hive.intent_data import REVISION, digest
from scope.capture import recipe
from scope.edits import Batch, Coordinates
from scope.fit import WIDTH
from scope.gate import Hybrid, ask_tools, combine
from scope.reuse import features
from scope.selection import top_margin
from scope.study import check_lock, state_file, unpack, write_new

from .budget import fold, selective
from .reserve import from_archive

METHODS = ("shared", "selective", "always", "folded")
SIZES = (1, 16)
WARMUPS = 1
PASSES = 8
# Each method occupies each position once and follows each other method once.
ORDERS = tuple(tuple(METHODS[(j + i) % 4] for j in (0, 1, 3, 2)) for i in range(4))


@dataclass(frozen=True)
class Classifier:
    coords: Coordinates
    model: Hybrid
    prepared: tuple
    mix: float
    cutoff: float

    def predict(self, method, r, z, locale):
        """Compute every online operation after capture, including the final action table."""
        x = features(Batch(*self.coords.encode(r, z), locale, None))
        shared = calls = None
        if method == "folded":
            scores = ask_tools(self.prepared, x, locale, np.ones(len(x), dtype=bool))
        else:
            shared = self.model.system.model(x)
            if method == "shared":
                scores = shared
            elif method == "selective":
                scores, calls = selective(
                    shared, x, locale, self.model.tools, self.mix, self.cutoff
                )
            elif method == "always":
                calls = np.ones(len(x), dtype=bool)
                local = ask_tools(self.model.tools, x, locale, calls)
                scores = combine(shared, local, self.mix, calls)
            else:
                raise ValueError("Unknown classifier")
        labels, exceptions = self.model.system.switch.call(scores.argmax(1), locale)
        return labels, exceptions, calls, shared


def read_rows(file):
    with file.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    fields = ("family", "locale", "margin", "call", "lookup", *METHODS)
    data = {k: np.array([row[k] for row in rows], dtype=float if k == "margin" else int)
            for k in fields}
    if len(rows) != 2448 or not np.array_equal(data["locale"], np.tile(np.arange(4), 612)):
        raise ValueError("Expected four ordered locales for each of 612 families")
    ids = np.unique(data["family"])
    if len(ids) != 612 or not np.array_equal(data["family"], np.repeat(ids, 4)):
        raise ValueError("Unexpected family order")
    if not np.array_equal(data["always"], data["folded"]):
        raise ValueError("The two implementations of the constant blend disagree")
    return data


def load(args):
    """Bind the model, calibration, reserve features and recorded decisions before timing."""
    prior = args.prior / "selection.json"
    calibration = args.prior / "native.csv"
    lock = args.results / "lock.json"
    csv_file = args.results / "reserve.csv"
    cache = args.cache / "reserve.npz"
    design = json.loads(lock.read_bytes())
    summary = json.loads((args.results / "summary.json").read_bytes())
    capture = json.loads(cache.with_suffix(".json").read_bytes())
    original = check_lock(args.prior_cache, prior)["plans"]["native"]
    code = hashlib.sha256()
    for filename in ("budget.py", "reserve.py", "reserve.md", "../replication/data.py"):
        code.update((Path(__file__).parent / filename).read_text(encoding="utf8").encode())
    if (
        code.hexdigest() != design["code"]
        or digest(prior) != design["prior"]
        or digest(calibration) != design["calibration"]
        or from_archive(calibration) != design["boundary"]
        or not (design["mix"] == original["routing"]["always"]["mix"] == 0.25)
        or digest(lock) != summary["lock"]
        or digest(csv_file) != summary["decisions"]
    ):
        raise ValueError("Changed reserve, selection or calibration")
    if (
        capture["recipe"] != recipe()
        or capture["checkpoint"] != REVISION
        or capture["data"] != design["data"]
        or digest(cache) != capture["sha256"]
    ):
        raise ValueError("Unexpected reserve features")
    rows = read_rows(csv_file)
    with np.load(args.prior_cache / "base.npz", allow_pickle=False) as base:
        coords = Coordinates.fit(base["r"], base["z"], WIDTH)
    with np.load(cache, allow_pickle=False) as stored:
        r, z = stored["r"], stored["z"]
    if (
        r.shape != (2448, 896) or z.shape != (2448, 4864)
        or r.dtype != z.dtype or r.dtype != np.float32
    ):
        raise ValueError("Expected float32 Qwen residuals and down-projection inputs")
    model = unpack(state_file(args.prior_cache, "native"))[0]
    prepared = fold(model.system.model, model.tools, design["mix"])
    runner = Classifier(coords, model, prepared, design["mix"], design["boundary"]["threshold"])
    binding = dict(lock=summary["lock"], decisions=summary["decisions"],
                   features=capture["sha256"], state=original["state"])
    return runner, r, z, rows, binding


def batches(r, z, locale, size):
    """Create input views only. No scaling or locale grouping is cached."""
    if size < 1 or len(r) != len(z) or len(z) != len(locale) or not len(r) or len(r) % size:
        raise ValueError("Expected complete batches of aligned inputs")
    return [(r[j:j + size], z[j:j + size], locale[j:j + size]) for j in range(0, len(r), size)]


def verify(runner, inputs, saved):
    """Replay the exact timed entry point for every method at each batch size."""
    checks = {}
    for method in METHODS:
        outputs = [runner.predict(method, *part) for part in inputs]
        labels = np.concatenate([o[0] for o in outputs])
        if not np.array_equal(labels, saved[method]):
            raise ValueError(f"Different {method} decisions before timing")
        checks[method] = len(labels)
        if method == "selective":
            for index, key in ((1, "lookup"), (2, "call")):
                if not np.array_equal(np.concatenate([o[index] for o in outputs]), saved[key]):
                    raise ValueError(f"Different {key} flags before timing")
            margins = top_margin(np.vstack([o[3] for o in outputs]))
            if not np.allclose(margins, saved["margin"], rtol=0, atol=1e-10):
                raise ValueError("Different shared margins before timing")
    return checks


def summarize(times, size):
    """Separate typical call latency from cost averaged over all traffic."""
    q1, median, q3 = np.quantile(times, [0.25, 0.5, 0.75]) / 1000
    means = times.mean(axis=1) / (1000 * size)
    return dict(
        timed_calls=int(times.size),
        call_us=dict(p25=float(q1), median=float(median), p75=float(q3)),
        pass_us_per_message=means.tolist(),
        median_pass_us_per_message=float(np.median(means)),
    )


def measure(runner, inputs, size):
    times = {k: np.empty((PASSES, len(inputs)), dtype=np.int64) for k in METHODS}
    for turn in range(-WARMUPS, PASSES):
        for j, part in enumerate(inputs):
            for method in ORDERS[(j + turn) % len(ORDERS)]:
                if turn < 0:
                    runner.predict(method, *part)
                    continue
                start = perf_counter_ns()
                runner.predict(method, *part)
                elapsed = perf_counter_ns() - start
                times[method][turn, j] = elapsed
    return {k: summarize(values, size) for k, values in times.items()}


def run(args):
    if args.out.exists():
        raise FileExistsError("Choose a new output file")
    runner, r, z, rows, binding = load(args)
    inputs = {n: batches(r, z, rows["locale"], n) for n in SIZES}
    checks = {str(n): verify(runner, parts, rows) for n, parts in inputs.items()}
    results = {str(n): measure(runner, parts, n) for n, parts in inputs.items()}
    blas = np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]
    report = dict(
        inputs=binding,
        environment=dict(
            system=platform.system(), architecture=platform.machine() or sysconfig.get_platform(),
            python=platform.python_version(),
            numpy=np.__version__, blas=blas.get("name"), blas_version=blas.get("version"),
            configured_blas_threads=1, cached_dtype="float32", classifier_dtype="float64",
        ),
        messages=len(r), families=len(np.unique(rows["family"])),
        selective_calls=int(rows["call"].sum()), selective_lookups=int(rows["lookup"].sum()),
        mix=runner.mix, cutoff=runner.cutoff, warmup_passes=WARMUPS, timed_passes=PASSES,
        clock="perf_counter_ns", verified_predictions=checks, by_batch_size=results,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_new(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=Path("results/scope"))
    parser.add_argument("--prior-cache", type=Path, default=Path("cache/scope"))
    parser.add_argument("--results", type=Path, default=Path("results/forwarding"))
    parser.add_argument("--cache", type=Path, default=Path("cache/forwarding"))
    parser.add_argument("--out", type=Path, default=Path("runs/runtime.json"))
    run(parser.parse_args())
