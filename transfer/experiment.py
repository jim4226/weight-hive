"""One post-delivery reading per new device. Run from the root with python -m transfer.experiment."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from micro import experiment as ex  # Sets CPU-only execution and two threads before imports.
from micro import child
import numpy as np
import torch

SEEDS = (101, 103, 107, 109, 113)
METHODS = ("persistent", "reset", "linear", "slope")
SNAPSHOTS = {1: "one", 128: "after_A", 256: "after_B", 384: "return_A"}
REGIMES = {"A": 1, "B": -1, "nominal": 0}


def device(rng):
    """As in micro, keeping the latent coefficients on the simulator side only."""
    c = rng.uniform(-ex.WIDTHS, ex.WIDTHS)
    y = ex.ANCHORS + ex.SUPPORT_BASIS @ c + rng.normal(0, ex.NOISE, 9)
    return torch.tensor(y, dtype=torch.float32), c


def operating(c, x, sign):
    return x + ex.basis(x) @ c + sign * 0.60 * c[0] * x


class Writer:
    """A frozen feature extractor and one mutable matrix. No optimizer or example memory."""

    def __init__(self, original, method):
        if method not in METHODS:
            raise ValueError("unknown writer")
        self.net = deepcopy(original).requires_grad_(False)
        self.method = method
        self.weight = self.net.writer[-1].weight
        if method == "linear":
            self.weight = torch.zeros(10, 9)
        elif method == "slope":
            self.weight = torch.tensor(0.0)
        elif method == "reset":
            self.initial = self.weight.clone()

    def emit(self, anchors):
        head = self.net.emit(anchors)
        r = (anchors - self.net.anchors) / 0.20
        if self.method == "linear":
            head += self.weight @ r
        elif self.method == "slope":
            head[1] += self.weight * r.mean()
        return child.LAYOUT.pack(*torch.cat((self.net.slopes, self.net.biases, head)).tolist())

    def learn(self, anchors, x, error):
        r = (anchors - self.net.anchors) / 0.20
        if self.method == "slope":
            g = x * r.mean()
        else:
            p = self.net.features(torch.tensor([x], dtype=torch.float32))[0]
            h = r if self.method == "linear" else self.net.writer[:-1](r)
            g = torch.outer(p, h)
        self.weight.add_(0.25 * error * g / (0.05 + g.square().sum()))
        if self.method == "reset":
            self.weight.copy_(self.initial)


def event(writers, rng, sign, first):
    anchors, c = device(rng)
    issued = {k: w.emit(anchors) for k, w in writers.items()}
    # No operating information is available until every child has been issued.
    x = float(rng.choice([-0.9, 0.9]))
    check = {}
    for k, w in writers.items():
        target = float(operating(c, np.array([x]), 0 if k == "nominal" else sign)[0])
        error = target - child.predict(issued[k], [x])[0]
        w.learn(anchors, x, error)
        if first and k == "persistent":
            after = target - child.predict(w.emit(anchors), [x])[0]
            check = {"before": abs(error), "after": abs(after)}
    return check  # No child, context or label survives the event.


def work(original, rng):
    writers = {k: Writer(original, k) for k in METHODS}
    writers["nominal"] = Writer(original, "persistent")
    snapshots = {}
    for n in range(1, 385):
        checked = event(writers, rng, -1 if 128 < n <= 256 else 1, n == 1)
        if n == 1:
            first_check = checked
        if n == 128:
            nominal = writers.pop("nominal")
        if n in SNAPSHOTS:
            # Measurement only. No checkpoint feeds back into the work stream.
            snapshots[SNAPSHOTS[n]] = deepcopy({k: writers[k] for k in METHODS})
    return snapshots, nominal, first_check


def probe(snapshots, nominal, rng, count=128):
    """Read the sealed panel only after all learning has ended."""
    grid = ex.QUERY.tolist()
    totals = {stage: {k: np.zeros(3) for k in METHODS} for stage in snapshots}
    null_error = 0.0
    for _ in range(count):
        anchors, c = device(rng)
        truth = np.stack([operating(c, ex.QUERY, s) for s in REGIMES.values()])
        for stage, writers in snapshots.items():
            for name, w in writers.items():
                pred = child.predict(w.emit(anchors), grid)
                totals[stage][name] += np.sqrt(np.mean((truth - pred)**2, axis=1))
        baseline = child.predict(nominal.emit(anchors), grid)
        null_error += float(np.sqrt(np.mean((truth[-1] - baseline)**2)))
    return {s: {k: dict(zip(REGIMES, (v / count).tolist())) for k, v in arms.items()}
            for s, arms in totals.items()}, null_error / count


def reset_test(writer, original, rng):
    """Close the intervention by removing only the writer's accumulated changes."""
    initial = Writer(original, "persistent")
    anchors = [device(rng)[0] for _ in range(32)]
    changed = sum(writer.emit(row) != initial.emit(row) for row in anchors)
    writer.weight.copy_(original.writer[-1].weight.detach())
    if any(writer.emit(row) != initial.emit(row) for row in anchors):
        raise ValueError("Reset did not reproduce the original child bytes")
    return {"devices": len(anchors), "different_before": changed, "different_after": 0}


def run(seed):
    train, stream, test, final = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    original = ex.train(seed, train)
    original.zero_grad(set_to_none=True)
    snapshots, nominal, check = work(original, stream)
    scores, null = probe(snapshots, nominal, test)
    reset = reset_test(snapshots["return_A"]["persistent"], original, final)
    return dict(seed=seed, rmse=scores, nominal_branch_rmse=null, first_check=check, reset=reset)


def contrasts(run):
    scores = run["rmse"]
    a = scores["after_A"]["persistent"]
    b = scores["after_B"]["persistent"]
    frozen = scores["after_A"]["reset"]
    paired = {"A_minus_" + k: a["A"] - scores["after_A"][k]["A"] for k in METHODS[1:]}
    paired.update({
        "one_update_on_A": scores["one"]["persistent"]["A"] - frozen["A"],
        "one_update_on_B": scores["one"]["persistent"]["B"] - frozen["B"],
        "switch_to_B_before_feedback": a["B"] - frozen["B"],
        "B_after_feedback": b["B"] - frozen["B"],
        "forgetting_A_after_B": b["A"] - a["A"],
        "return_A_minus_reset": scores["return_A"]["persistent"]["A"] - frozen["A"],
        "after_A_on_nominal": a["nominal"] - frozen["nominal"],
        "nominal_drift": run["nominal_branch_rmse"] - frozen["nominal"],
    })
    return paired


def summarize(runs):
    if tuple(r["seed"] for r in runs) != SEEDS:
        raise ValueError("Need all five prespecified seeds")
    values = [contrasts(r) for r in runs]
    paired = {}
    for k in values[0]:
        v = np.asarray([d[k] for d in values])
        mean, lower = float(v.mean()), int(np.sum(v < 0))
        half = float(2.776445 * v.std(ddof=1) / np.sqrt(len(v)))
        paired[k] = dict(mean=mean, lo=mean-half, hi=mean+half, lower_seeds=lower)
        if k.startswith("A_minus_"):
            paired[k]["useful"] = mean <= -0.002 and lower >= 4
    return dict(paired=paired, runs=runs, python=sys.version.split()[0],
                numpy=np.__version__, torch=str(torch.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="A new JSON file. Defaults to stdout.")
    args = cli.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError("Choose a fresh results file")
    result = summarize([run(s) for s in SEEDS])
    text = json.dumps(result, allow_nan=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            print(text, file=f)
    else:
        print(text)
