"""A small shared classifier, personal weight corrections and paired evaluation."""
import argparse
from dataclasses import dataclass
import json
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np

if __package__:
    from . import hapt
else:
    import hapt


def standardize(x, mean, scale):
    x = np.atleast_2d(x)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
        raise ValueError("Expected 24 finite features per window")
    z = np.clip((x - mean) / scale, -5, 5)
    return np.column_stack((z, np.ones(len(z))))


@dataclass(frozen=True)
class Shared:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def design(self, x):
        return standardize(x, self.mean, self.scale)

    def __call__(self, x):
        return 1 + np.argmax(self.design(x) @ self.weights, axis=1)


@dataclass(frozen=True)
class Personal:
    parent: Shared
    delta: np.ndarray

    def __call__(self, x):
        return 1 + np.argmax(self.parent.design(x) @ (self.parent.weights + self.delta), axis=1)


def fit(data, penalty):
    x, y = data
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    z = standardize(x, mean, scale)
    mass = 1 / (6 * np.bincount(y)[y])
    left = z.T * mass
    w = np.linalg.solve(left @ z + penalty*np.eye(25), left @ np.eye(6)[y-1])
    return Shared(mean, scale, w.astype("f"))


def adapt(parent, feedback, penalty):
    """Recursive least squares around frozen scores. Discard the inverse after the update."""
    z, y = parent.design(feedback[0]), np.asarray(feedback[1])
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Expected a positive ridge penalty")
    if (y.shape != (len(z),) or not len(z) or not np.issubdtype(y.dtype, np.integer)
            or not np.isin(y, hapt.CLASSES).all()):
        raise ValueError("Expected one activity label in 1-6 per calibration window")
    targets = np.eye(6)[y-1] - z @ parent.weights
    delta = np.zeros((25, 6))
    inverse = np.eye(25) / (penalty * len(y))
    for row, target in zip(z, targets):
        v = inverse @ row
        gain = v / (1 + row @ v)
        delta += np.outer(gain, target - row @ delta)
        inverse -= np.outer(gain, v)
    return Personal(parent, delta.astype("f"))


def nearest(parent, support, query):
    x, y = support
    z = parent.design(x)
    centers = np.stack([z[y == k].mean(0) for k in hapt.CLASSES])
    distances = np.sum((parent.design(query)[:, None, :] - centers)**2, axis=2)
    return 1 + np.argmin(distances, axis=1)


def recalls(y, prediction):
    return np.array([np.mean(prediction[y == k] == k) for k in hapt.CLASSES])


def evaluate(parent, episodes, personal_penalty, pooled_penalty):
    """All measurements returned here remain in memory until aggregation."""
    feedback = [s for s, _ in episodes]
    # Use ephemeral slots for routing. No identifier goes into a feature or weight.
    tools = {i: adapt(parent, s, personal_penalty) for i, s in enumerate(feedback)}
    pooled = adapt(parent, hapt.concatenate(feedback), pooled_penalty)
    rows = []
    for i, (support, (x, y)) in enumerate(episodes):
        others = [recalls(y, t(x)) for j, t in tools.items() if j != i]
        rows.append({
            "shared": recalls(y, parent(x)),
            "personal": recalls(y, tools[i](x)),
            "pooled": recalls(y, pooled(x)),
            "centroid": recalls(y, nearest(parent, support, x)),
            "wrong_person": np.mean(others, axis=0),
        })
    return {arm: np.stack([r[arm] for r in rows]) for arm in rows[0]}


def training_data(people):
    return hapt.concatenate(rec for person in people for rec in person)


def tune(people):
    """Three interleaved subject folds, exclusively inside the UCI training set."""
    folds = []
    for offset in range(3):
        data = training_data([p for i, p in enumerate(people) if i % 3 != offset])
        held = [hapt.episode(p) for p in people[offset::3]]
        folds.append((data, held))

    def best(scores):
        return max(scores, key=lambda k: (round(np.mean(scores[k]), 12), k))

    shared_scores = {}
    for k in (0.0001, 0.001, 0.01, 0.1, 1.0):
        shared_scores[k] = []
        for data, held in folds:
            parent = fit(data, k)
            shared_scores[k].extend(recalls(y, parent(x)) for _, (x, y) in held)
    shared = best(shared_scores)
    scores = {"personal": {}, "pooled": {}}
    for data, held in folds:
        parent = fit(data, shared)
        for k in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
            by_arm = evaluate(parent, held, k, k)
            for arm in scores:
                scores[arm].setdefault(k, []).extend(by_arm[arm])
    return {"shared": shared, **{arm: best(values) for arm, values in scores.items()}}


def summarize(scores):
    # People are the resampling units. Reuse the same draws across paired comparisons.
    arms = {"personal", "shared", "pooled", "centroid", "wrong_person"}
    if set(scores) != arms or any(v.shape != (9, 6) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Every method requires six recalls for each of nine held-out people")
    accuracy = {arm: 100 * values.mean(axis=1) for arm, values in scores.items()}
    n = len(accuracy["personal"])
    draws = np.random.default_rng(341).integers(n, size=(20_000, n))
    comparisons = {}
    for arm, values in accuracy.items():
        if arm == "personal":
            continue
        diff = accuracy["personal"] - values
        interval = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        comparisons[arm] = {
            "difference_pp": float(diff.mean()), "interval_pp": interval.tolist(),
            "wins": int((diff > 1e-9).sum()), "losses": int((diff < -1e-9).sum()),
            "ties": int((np.abs(diff) <= 1e-9).sum()),
        }
    ref = comparisons["shared"]
    passed = (ref["difference_pp"] >= 2 and ref["wins"] >= 6
              and all(c["difference_pp"] > 0 for c in comparisons.values()))
    return {
        "criterion_met": passed,
        "mean_balanced_accuracy_pct": {a: float(v.mean()) for a, v in accuracy.items()},
        "personal_minus": comparisons,
        "mean_recall_pct_in_activity_order": {a: (100*v.mean(0)).tolist() for a, v in scores.items()},
    }


def run(cache):
    with hapt.archive(cache) as z:
        train, test = hapt.split_ids(z)
        people = hapt.people(z, train)
        penalties = tune(people)
        data = training_data(people)
        parent = fit(data, penalties["shared"])
        # Read held-out sensor streams only after selecting every setting.
        episodes = [hapt.episode(p) for p in hapt.people(z, test)]
    scores = evaluate(parent, episodes, penalties["personal"], penalties["pooled"])
    return {
        "archive_sha256": hapt.SHA256, "penalties": penalties,
        "training_people": len(train), "test_people": len(test),
        "training_windows": len(data[1]),
        "feedback_windows": sum(len(y) for (_, y), _ in episodes),
        "query_windows": sum(len(y) for _, (_, y) in episodes),
        **summarize(scores),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="External directory for the UCI ZIP (76 MiB)")
    args = parser.parse_args()
    print(json.dumps(run(args.cache), allow_nan=False, indent=2))
