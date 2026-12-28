"""Public schedule. Every order, orientation and policy starts at the same checkpoint."""

from hashlib import sha256
from pathlib import Path

VERSION = "wh-test-and-fork-1"
STUDY = tuple(range(5, 60))
CHECKS = (0, 11, 22, 33, 44)
MODELS = ("qwen", "smol")
FOLDS = 5
ORDERS = 8
N = 48
PUBLIC = Path("results/prospect")
OUTPUT = Path("runs/prospect")
LOCK = PUBLIC / "protocol.json"
MODEL_VOTES = ("model", "checked", "agreement", "blind", "student", "frozen_checked")
TRAJECTORIES = (
    *MODEL_VOTES,
    "rule",
    "rule_checked",
    "random_checked",
    "share",
    "share_checked",
    "fork",
    "fork_checked",
)
STATIC = ("base", "paired", "offset", "local48", "two_shot")
POLICIES = (*TRAJECTORIES, *STATIC)
ACTIONS = ("keep", "share", "fork")


def code(*parts):
    return sha256("|".join(map(str, (VERSION, *parts))).encode("ascii")).hexdigest()


def schedule(fold, seed):
    if fold not in range(FOLDS) or seed not in range(ORDERS):
        raise ValueError("Invalid fold or seed")
    panel = STUDY[fold::FOLDS]
    stream = sorted(set(STUDY) - set(panel), key=lambda i: code("stream", fold, seed, i))
    return panel, tuple(stream)


def runs():
    for fold in range(FOLDS):
        for seed in range(ORDERS):
            panel, stream = schedule(fold, seed)
            for flip in (0, 1):
                yield fold, seed, flip, panel, stream


def replay(fold, seed, stream, t):
    """16 distinct old task/row pairs. Hash priorities, same rows in separate blocks."""
    if not 0 <= t < len(stream):
        raise ValueError("Step out of bounds")
    return tuple(
        sorted(
            ((i, k) for i in stream[:t] for k in range(16)),
            key=lambda pair: code("again", fold, seed, t, *pair),
        )[:16]
    )


def random_action(fold, seed, t):
    return int(code("place", fold, seed, t), 16) % 3
