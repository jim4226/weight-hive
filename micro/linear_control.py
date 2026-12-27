"""Exploratory control after seeing the main results. No simulator basis at fitting time."""
import json
from pathlib import Path

if __package__:
    from . import experiment as ex
else:
    import experiment as ex

import numpy as np


def fit(rng, steps=2000):
    # Fit noisy anchor residuals -> clean query residuals on the same training
    # stream. Accumulate sufficient statistics, never the individual devices.
    xx, xy = np.zeros((9, 9)), np.zeros((9, 128))
    for _ in range(steps):
        labels, targets = ex.simulate(rng, 128)
        x, y = labels - ex.ANCHORS, targets - ex.QUERY
        xx += x.T @ x
        xy += x.T @ y
    # Project that map onto the child's fixed initial features. The resulting
    # 9-by-10 matrix emits child weights for predictions at arbitrary readings.
    slopes, biases = np.full(8, 2.5), np.linspace(2.5, -2.5, 8)
    h = np.tanh(ex.QUERY[:, None]*slopes + biases)
    features = np.column_stack((np.ones_like(ex.QUERY), ex.QUERY, h))
    matrix = np.linalg.lstsq(features, np.linalg.solve(xx, xy).T, rcond=None)[0].T.astype("f")

    def emit(row):
        head = (row - ex.ANCHORS) @ matrix
        head[1] += 1
        return ex.child.LAYOUT.pack(*slopes, *biases, *head)
    return emit


def run(seed):
    training, _, test = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    emit = fit(training)
    support, clean = ex.simulate(test, 64)
    fresh, _, _, refreshed = ex.deploy(support, emit)
    return {"seed": seed, "rmse": ex.rmse(fresh, clean),
            "refreshed": ex.rmse(refreshed, clean + ex.SHIFT)}


if __name__ == "__main__":
    original = json.loads(Path(__file__).with_name("results.json").read_text())["runs"]
    runs = [run(seed) for seed in ex.SEEDS]
    if [r["seed"] for r in original] != list(ex.SEEDS):
        raise ValueError("Mismatched seeds")
    scores = np.array([r["rmse"] for r in runs])
    delta = scores - [r["rmse"]["emitted"] for r in original]
    print(json.dumps({"exploratory": True, "runs": runs, "mean": float(scores.mean()),
                      "sd": float(scores.std(ddof=1)), "linear_minus_emitted": float(delta.mean()),
                      "refreshed_mean": float(np.mean([r["refreshed"] for r in runs]))},
                     indent=2, allow_nan=False))
