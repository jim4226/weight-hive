"""Exploratory application to the stronger starting point. No new model calls."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np

from direct.core import unit
from hive.evaluate import csv_out
from routing.collect import require_frozen, router
from .policy import classify, features, STRENGTHS, PRIOR, BLOCK
from .split import locked
from .study import collect, fit, make_table, read_vectors, result, seal, targets


def update(w, x, truth, strength):
    """Implement the same rejection rule with a non-unit initial matrix."""
    if w.ndim != 2 or not np.isfinite(w).all() or strength not in STRENGTHS:
        raise ValueError("Invalid readout")
    x = features(x, w.shape[1])
    if (
        truth.shape != (len(x),)
        or truth.dtype.kind not in "iu"
        or not np.all((truth >= 0) & (truth < len(w)))
    ):
        raise ValueError("Invalid scoring vector")
    total = np.zeros_like(w, dtype=float)
    count = np.zeros(len(w), dtype=np.int64)
    issued = []
    current = w.copy()
    for i in range(0, len(x), BLOCK):
        block = x[i : i + BLOCK]
        ids = classify(block, current)
        issued.extend(ids.tolist())
        rejected = ids != truth[i : i + BLOCK]
        # The updater only observes the rejection mask and its own outputs.
        k = ids[rejected]
        np.add.at(total, k, block[rejected])
        np.add.at(count, k, 1)
        current = w - (strength / (PRIOR + count))[:, None] * total
    return current, np.array(issued)


def train(w, x, y, dev, t):
    states, issued, votes, counts = [], {}, {}, []
    for j, a in enumerate(STRENGTHS):
        k = "s" + str(j)
        state, answers = update(w, x, y, a)
        issued[k] = answers
        states.append(state)
        votes[k] = classify(dev, state)
        counts.append(int((votes[k] == t).sum()))
    return states, issued, votes, int(np.argmax(counts))


def run(p):
    if p.out.exists():
        raise FileExistsError("Use a new results folder")
    require_frozen(p.routing, p.direct)
    data = locked(p.assets)
    initial = router(p.routing)
    base = json.loads((p.oncall / "environment.json").read_bytes())
    _, _, choice, params = fit(initial, data["train"], data["dev"], p.oncall, p.routing)
    if seal(p.routing, p.oncall, base["device"], params, choice) != json.loads(
        (p.cache / "fit.json").read_bytes()
    ):
        raise ValueError("Different original parameters")
    w = params["ridge"][0]
    x = unit(read_vectors(p.oncall, "first.npz", "first")[0] - initial.center)
    dev = unit(read_vectors(p.routing, "routing.npz", "digest")[0] - initial.center)
    y = targets(data["train"])
    t = targets(data["dev"])
    states, issued, votes, selected = train(w, x, y, dev, t)
    # Read only already captured feature blocks, after selecting all parameters.
    q = collect(p.assets, p.cache, base["device"], lambda: None, [r[1] for r in data["test"]], True)
    z = unit(q - initial.center)
    test = {f"s{j}": classify(z, a) for j, a in enumerate(states)}
    end = targets(data["test"])
    metrics = {k: result(a, test["s0"], end) for k, a in test.items()}
    picked = metrics[f"s{selected}"]
    summary = dict(
        train={k: int((a == y).sum()) for k, a in issued.items()},
        dev={k: int((a == t).sum()) for k, a in votes.items()},
        test=metrics,
        selected=selected,
        passed=picked["correct"] >= metrics["s0"]["correct"] + 21,
    )
    p.out.mkdir(parents=True)
    for k, s in zip(("train", "dev", "test"), (issued, votes, test), strict=True):
        csv_out(p.out / (k + ".csv"), make_table(data[k], s))
    (p.out / "summary.json").write_bytes(
        (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    print("Development index", selected, "Selected multiplier", STRENGTHS[selected])
    for k, m in metrics.items():
        print(k, summary["dev"][k], m["correct"], m["fixed"], m["broken"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    for key in ("direct", "routing", "oncall", "cache"):
        parser.add_argument(
            "--" + key, type=Path, default=Path("cache") / ("rejection" if key == "cache" else key)
        )
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
