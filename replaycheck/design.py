"""Arm-independent schedules, same-state counterfactuals and audit sampling."""

import hashlib
import json
from pathlib import Path

ROOT = Path("cache/replaycheck")
OUT = Path("results/replaycheck")
PAPER = OUT / "lock.json"
CAL = OUT / "calibration.json"
VERSION = "wh-affected-1"
MODELS = ("large", "qwen", "smol")
ARMS = ("original", "exposed", "random")
# The additional two gates are diagnostics on original states only.
DIAGNOSTICS = ("omit_only", "spread_only")
FAMILIES = 37
PANEL = 7
ORDERS = 4
N = FAMILIES - PANEL
SIZE = 16
TEST = 48
KEEP, SHARE, FORK = range(3)
TOLERANCE = 1.0  # percentage point of immediate gain
PRIMARY = "large"


def data(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def hashcode(*parts):
    return hashlib.sha256(data([VERSION, *parts])).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule(fold, seed):
    """Walk round the shuffled registry. Every family has the same panel frequency."""
    panel = tuple((fold + k) % FAMILIES for k in range(PANEL))
    order = sorted(set(range(FAMILIES)) - set(panel), key=lambda i: hashcode("order", fold, seed, i))
    return panel, tuple(order)


def runs():
    for fold in range(FAMILIES):
        for seed in range(ORDERS):
            panel, stream = schedule(fold, seed)
            for j in (0, 1):
                yield fold, seed, j, panel, stream


def priority(fold, seed, earlier):
    """One permutation of distinct (task, row) pairs. Labels never enter."""
    t = len(earlier)
    return tuple(sorted(
        ((i, k) for i in earlier for k in range(SIZE)),
        key=lambda p: hashcode("replay", fold, seed, t, *p),
    ))


def spread(pairs):
    """Use the first distinct keys, then a second row per key, etc."""
    if not pairs:
        return ()
    depth = {}
    result = []
    for pair in pairs:
        i = pair[0]
        depth[i] = depth.get(i, 0) + 1
        result.append((depth[i], pair))
    return tuple(p for _, p in sorted(result, key=lambda a: a[0])[:SIZE])


def samples(pairs, clones):
    """Skip immune keys and/or cover distinct keys. Fall back when none is exposed."""
    original = pairs[:SIZE]
    free = tuple(p for p in pairs if p[0] not in clones)
    return original, spread(free) if free else original, free[:SIZE] or original, spread(pairs)


def coin(fold, seed, t, rate):
    """Shared uniform across label orders and architectures. No access to outcomes."""
    n, d = rate
    if not 0 <= n <= d or d < 1:
        raise ValueError("Invalid frequency")
    return int(hashcode("coin", fold, seed, t), 16) * d < n * (1 << 256)


def actions(suggestion, current, deltas, exposed, toss):
    """The controller already voted. A veto can only turn its choice into KEEP."""
    if current <= 0:
        return (KEEP,) * 5
    if suggestion != SHARE or not exposed:
        return (suggestion,) * 5
    a, b, c, d = deltas
    return tuple(int(ok) for ok in (a >= 0, b >= 0, toss, c >= 0, d >= 0))
