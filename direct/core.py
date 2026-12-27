"""Pure NumPy logic for choosing and auditing constrained rank-one updates."""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np

from hive.intent_data import digest, fetch

REV = "57ec275d8078af65b7731c2a98be812d844a6d6b"
URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/" + REV + "/banking_data/"
FILES = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
N = 8
BUDGET = 8
DRAWS = 100
JOBS = 38
BIASES = np.array([0.0] + [s * x for x in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0) for s in (-1, 1)])


def prepare(root: Path):
    for split, sha in FILES.items():
        fetch(URL + split + ".csv", root / "banking" / (split + ".csv"), sha)


def load_rows(root, split):
    filename = root / "banking" / (split + ".csv")
    if digest(filename) != FILES[split]:
        raise ValueError("Banking77 file does not match the protocol")
    data = {}
    with filename.open("r", encoding="utf-8", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            data.setdefault(row["category"], []).append((i, row["text"].strip()))
    if len(data) != 77 or min(map(len, data.values())) < 16:
        raise ValueError("Unexpected class count")
    if split == "test" and any(len(rows) != 40 for rows in data.values()):
        raise ValueError("Unexpected number of test queries")
    return data


def pairs(data):
    labels = np.random.default_rng(202612271).permutation(sorted(data))[: 2 * JOBS].tolist()
    return list(zip(labels[::2], labels[1::2]))


def train_examples(train, names, j):
    rng = np.random.default_rng(3000 + j)
    keys, gate = [], []
    for number, name in enumerate(names):
        indices = rng.permutation(len(train[name]))[:16]
        items = [(*train[name][i], number) for i in indices]
        keys.extend(items[:4])
        gate.extend(items[4:])
    rng.shuffle(keys)
    return keys + gate


def test_examples(data, names):
    return [(*row, number) for number, name in enumerate(names) for row in data[name]]


def labels(rows):
    return np.array([r[2] for r in rows], dtype=np.int64)


def normalized(s):
    return " ".join(s.casefold().split())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def require_finite(*arrays):
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Non-finite edit or observation")


@dataclass
class Table:
    # Expected change before RMS normalization per edit coordinate and case.
    original: np.ndarray
    effects: np.ndarray
    rms2: np.ndarray
    cross: np.ndarray
    norm: float

    def __post_init__(self):
        require_finite(self.original, self.effects, self.rms2, self.cross, self.norm)
        if self.effects.shape != (len(self.original), N) or np.any(self.rms2 <= 0):
            raise ValueError("Invalid feature dimensions")

    def __getitem__(self, idx):
        return Table(
            self.original[idx], self.effects[idx], self.rms2[idx], self.cross[idx], self.norm
        )

    def margin(self, c):
        c = np.asarray(c)
        require_finite(c)
        if c.ndim < 1 or c.shape[-1] != N:
            raise ValueError("Expected eight edit coordinates")
        effect = c @ self.effects.T
        den = self.rms2 + effect * (self.cross + self.norm * effect)
        if np.any(den <= 0):
            raise ValueError("RMS must be positive")
        return (self.original + effect) / np.sqrt(den)

    def hits(self, c, gold):
        return ((self.margin(c) > 0) == gold).sum(axis=-1)


@dataclass
class Basis:
    d: np.ndarray
    axis: np.ndarray
    directions: np.ndarray
    eps: float

    @classmethod
    def build(cls, d, features, eps):
        x, r = features.z.astype(float), features.residual.astype(float)
        d = np.asarray(d, dtype=float)
        require_finite(x, r, d, eps)
        if x.shape[0] != N or r.shape != (N, len(d)) or d @ d <= 1e-12 or eps <= 0:
            raise ValueError("Invalid edit basis")
        gram = x @ x.T
        penalty = 1e-5 * np.diag(gram).mean()
        if penalty <= 0:
            raise ValueError("Missing key signal")
        # For each key a unit change means roughly four B-minus-A logits.
        rms = np.sqrt((r * r).mean(axis=1) + eps)
        directions = np.linalg.solve(gram + penalty * np.eye(N), x) * (4 * rms[:, None])
        return cls(d, d / (d @ d), directions, float(eps))

    def table(self, features):
        z = features.z.astype(float)
        raw = features.residual.astype(float)
        width = len(self.axis)
        return Table(
            raw @ self.d,
            z @ self.directions.T,
            (raw * raw).mean(axis=1) + self.eps,
            2 * (raw @ self.axis) / width,
            float(self.axis @ self.axis) / width,
        )

    def matrix(self, coordinates):
        values = np.asarray(coordinates)
        require_finite(values)
        if values.shape != (N,) or np.max(np.abs(values)) > 2 or np.any(values != values.astype(int)):
            raise ValueError("Only bounded integral updates can be merged")
        return np.outer(self.axis, values @ self.directions).astype(np.float32)


def select(gate, y, c, proposals):
    """Accept only a strict improvement, keeping the first candidate on a tie."""
    steps = np.asarray(proposals)
    if steps.ndim != 2 or steps.shape[1] != N or not np.isin(steps, [-1, 0, 1]).all():
        raise ValueError("Only {-1,0,1} edits allowed")
    candidates = np.concatenate([c[None], c[None] + steps], axis=0)
    scores = gate.hits(candidates, y)
    best = int(np.argmax(scores))
    return candidates[best], best, scores


def shuffled_search(gate, y, j):
    """Each row has an independent two-round budget. No cross-row selection."""
    steps = np.array(
        [
            np.random.default_rng([5000 + j, rep]).integers(-1, 2, size=(2, BUDGET, N))
            for rep in range(DRAWS)
        ]
    )
    c = np.zeros((DRAWS, N), dtype=int)
    for proposals in steps.transpose(1, 0, 2, 3):
        candidates = np.concatenate([c[:, None], c[:, None] + proposals], axis=1)
        idx = gate.hits(candidates, y).argmax(axis=1)
        c = candidates[np.arange(DRAWS), idx]
    return c


def baselines(train, y, j):
    keys, gate = train[:N], train[N:]
    zero = np.zeros(N, dtype=int)
    corrected = zero.copy()
    for _ in range(2):
        diff = y[:N] - (keys.margin(corrected) > 0).astype(int)
        corrected, _, _ = select(gate, y[N:], corrected, diff[None])
    biased = gate.margin(zero)[None, :] + BIASES[:, None]
    best = ((biased > 0) == y[N:]).sum(1).argmax()
    return corrected, float(BIASES[best]), shuffled_search(gate, y[N:], j)


def paired(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if delta.shape != (JOBS,):
        raise ValueError("Every pair must be present")
    rng = np.random.default_rng(61227)
    boot = rng.choice(delta, size=(10000, JOBS), replace=True).mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    wins = int((delta > 1e-12).sum())
    return dict(
        difference=float(delta.mean()),
        interval=[float(low), float(high)],
        wins=wins,
        losses=int((delta < -1e-12).sum()),
        passes=bool(delta.mean() >= 0.02 - 1e-12 and wins >= 20 and low > 1e-12),
    )
