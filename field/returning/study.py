"""Anonymous six-visit histories with a matched replacement intervention."""
from contextlib import contextmanager
from hashlib import file_digest
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

from field import study as base  # Cap BLAS threads before importing NumPy.
from field import hapt
import numpy as np

PENALTIES = (0.001, 0.01, 0.1, 1., 10., 100.)
RIDGE = tuple(product(PENALTIES, repeat=2))
NEIGHBORS = tuple(product((1, 3, 7, 15), (0., 0.1, 0.25, 0.5, 1.)))
GRID = {"pooled": RIDGE, "bank": RIDGE, "centers": NEIGHBORS, "examples": NEIGHBORS}
METHODS = ("frozen", "fresh", *GRID)
CONTROLS = tuple(name for name in METHODS if name != "bank")
EYE = np.eye(6)


@contextmanager
def local_archive(cache):
    """Fail closed on missing or changed data. This study never downloads."""
    with (Path(cache) / "hapt.zip").open("rb") as raw:
        if file_digest(raw, "sha256").hexdigest() != hapt.SHA256:
            raise ValueError("Archive does not match UCI HAPT v2.1")
        raw.seek(0)
        with ZipFile(raw) as z:
            yield z


def episode(recordings):
    """The first two distinct basic bouts are standing then sitting."""
    old, (x, y) = hapt.episode(recordings)
    cuts = np.flatnonzero(np.diff(y)) + 1
    if len(cuts) < 2:
        raise ValueError("Missing calibration bouts")
    i, j = cuts[:2]
    if (i < 2 or j - i < 2 or j > len(recordings[1][1]) or
            (y[0], y[i], y[j]) != (5, 4, 5) or
            not np.array_equal(np.unique(y[j:]), hapt.CLASSES)):
        raise ValueError("Unexpected bout order or activity coverage")
    selected = [0, 1, i, i + 1]
    return old, (x[selected], y[selected]), (x[j:], y[j:])


def pairs(n, target, rng):
    """Evaluator only. Each pair replaces one shuffled slot."""
    others = [i for i in range(n) if i != target]
    for five in combinations(others, 5):
        for replacement in others:
            if replacement not in five:
                order = rng.permutation(6)
                yield np.array((*five, target))[order], np.array((*five, replacement))[order]


def update(w, z, targets, penalty):
    """Regularized residual correction, optionally batched over old visits."""
    z = z.astype(float, copy=False)
    wt = z.swapaxes(-1, -2)
    gram = wt @ z + (z.shape[-2] * penalty) * np.eye(z.shape[-1])
    residual = wt @ (targets - z @ w)
    return (w + np.linalg.solve(gram, residual)).astype("f")


def store(w, history, grid):
    """Construct each method's history payload before supplying current data."""
    old = history.reshape(6, 12, -1)
    labels = EYE.repeat(2, axis=0)
    all_rows = old.reshape(72, -1)
    return {
        "bank": {a: update(w, old, labels, a) for a in dict.fromkeys(a for a, _ in grid["bank"])},
        "pooled": {a: update(w, all_rows, np.tile(labels, (6, 1)), a)
                   for a in dict.fromkeys(a for a, _ in grid["pooled"])},
        "centers": history.mean(axis=2).reshape(36, -1),
        "examples": all_rows,
    }


def bank_choice(w, prior, current):
    """No query or archive membership information enters selection."""
    options = np.concatenate((w[None], prior))
    x, y = current
    error = np.mean((x @ options - y) ** 2, axis=(1, 2))
    return options[error.argmin()]


def retrieval(payload, fresh, query, settings):
    """Each row of the query uses only its own distances to historical data."""
    stored = payload.astype(float)
    labels = np.tile(EYE.repeat(len(stored) // 36, axis=0), (6, 1))
    residual = labels - stored @ fresh
    distance = (stored ** 2).sum(1) - 2 * query @ stored.T  # omit constant per query
    order = np.argsort(distance, axis=1, kind="stable")[:, :max(k for k, _ in settings)]
    cumulative = residual[order].cumsum(1)
    current = query @ fresh
    for k, strength in settings:
        yield (k, strength), current + strength * cumulative[:, k - 1] / k


def predictions(w, payloads, current, fresh, query, grid):
    """One anonymous history. Complete head decisions before query scoring."""
    for name in ("pooled", "bank"):
        prior = {}
        for old_penalty, new_penalty in grid[name]:
            if old_penalty not in prior:
                head = payloads[name][old_penalty]
                prior[old_penalty] = bank_choice(w, head, current) if name == "bank" else head
            adapted = update(prior[old_penalty], *current, new_penalty)
            yield (name, (old_penalty, new_penalty)), query @ adapted
    for name in ("centers", "examples"):
        for setting, scores in retrieval(payloads[name], fresh, query, grid[name]):
            yield (name, setting), scores


def credits(y):
    """Integer units avoid turning a tie into a win through roundoff."""
    counts = np.bincount(y, minlength=7)[1:]
    if len(counts) != 6 or np.any(counts == 0):
        raise ValueError("Expected all six activities")
    common = np.lcm.reduce(counts)
    return common // counts[y - 1]


def history_rows(parent, episodes, fresh_penalty, grid, rng):
    """One row per person. Both conditions share the current data and query."""
    archive = np.stack([parent.design(x)[np.argsort(y, kind="stable")].reshape(6, 2, -1)
                        for (x, y), _, _ in episodes]).astype("f")
    w = parent.weights
    for index, (_, (x, c), (q, y)) in enumerate(episodes):
        current = parent.design(x), EYE[c - 1]
        fresh = update(w, *current, fresh_penalty)
        z = parent.design(q)
        mass = credits(y)

        def correct(scores):
            return mass[(1 + scores.argmax(1)) == y].sum()

        totals = {(name, s): np.zeros(2, dtype=np.int64)
                  for name, settings in grid.items() for s in settings}
        count = 0
        for pair in pairs(len(episodes), index, rng):
            count += 1
            for condition, ids in enumerate(pair):
                payloads = store(w, archive[ids], grid)
                for key, scores in predictions(w, payloads, current, fresh, z, grid):
                    totals[key][condition] += correct(scores)
        if not count:
            raise ValueError("A paired archive requires at least seven people")
        row = {key: value / (mass.sum() * count) for key, value in totals.items()}
        for name, weights in (("frozen", w), ("fresh", fresh)):
            row[name, ()] = np.full(2, correct(z @ weights) / mass.sum())
        yield row


def tune(people):
    """Fit and select using only the 21 training people."""
    folds = []
    for offset in range(3):
        data = base.training_data([p for i, p in enumerate(people) if i % 3 != offset])
        folds.append((data, [episode(p) for p in people[offset::3]]))

    def score(shared, fresh=None):
        scores = []
        for data, held in folds:
            parent = base.fit(data, shared)
            for _, (x, c), (q, y) in held:
                w = parent.weights
                if fresh is not None:
                    w = update(w, parent.design(x), EYE[c - 1], fresh)
                scores.append(base.recalls(y, 1 + (parent.design(q) @ w).argmax(1)))
        return round(float(np.mean(scores)), 12)

    shared = max((0.0001, 0.001, 0.01, 0.1, 1.), key=lambda a: (score(a), a))
    fresh = max(PENALTIES, key=lambda b: (score(shared, b), b))
    rng = np.random.default_rng(928)
    rows = [row for data, held in folds
            for row in history_rows(base.fit(data, shared), held, fresh, GRID, rng)]
    chosen = {"shared": shared, "fresh": fresh}
    for name, options in GRID.items():
        def rank(setting):
            value = np.mean([row[name, setting] for row in rows])
            first, second = setting
            return round(float(value), 12), first, -second if name in ("centers", "examples") else second

        chosen[name] = max(options, key=rank)
    return chosen


def run(cache):
    with local_archive(cache) as z:
        train, test = hapt.split_ids(z)
        people = hapt.people(z, train)
        settings = tune(people)
        parent = base.fit(base.training_data(people), settings["shared"])
        episodes = [episode(p) for p in hapt.people(z, test)]
    if sum(len(y) for _, _, (_, y) in episodes) != 630:
        raise ValueError("Unexpected follow-up window count")
    grid = {name: [settings[name]] for name in GRID}
    rows = list(history_rows(parent, episodes, settings["fresh"], grid, np.random.default_rng(928)))
    scores = {name: np.stack([row[name, settings[name] if name in grid else ()] for row in rows])
              for name in METHODS}
    return settings, scores
