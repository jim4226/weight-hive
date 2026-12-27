"""Deterministic article pairs from the unused complement of the interrupted study."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from articles import source as original

PATH = original.PATH
SEED = 510413
ELIGIBLE, CALIBRATION, EVALUATION = 602, 64, 154
BLOCKS, WIDTH = 4, 128
# Hash ordered zero-based positions in the original eligible list, before pairing.
DEV_SHA = "558052567f6a6caa06a0b21b694b3cd3551fff56424dc6634bc0bb5b1a40a62f"
PRIOR_SHA = "211852a5a033bc595cf3ee470b9e0ccdedcbb67d22e08ebc1db51978ea0eaf34"
EVAL_SHA = "e58ab49eeca163b061c601946496924387bbf882a7a5410b5c6744160e58611d"


def _indices(count):
    if (count, original.CALIBRATION, original.EVALUATION, original.BLOCKS, original.WIDTH) != (
        ELIGIBLE,
        CALIBRATION,
        384,
        BLOCKS,
        WIDTH,
    ):
        raise ValueError("Unexpected original article partitions")
    # Match articles.source.select exactly. Taking the first 448 elements
    # of a random permutation would produce a different historical sample.
    old = np.random.default_rng(original.SEED).choice(
        count, original.CALIBRATION + original.EVALUATION, replace=False
    )
    dev, prior = old[:CALIBRATION], old[CALIBRATION:]
    available = np.ones(count, dtype=bool)
    available[old] = False
    evaluation = np.random.default_rng(SEED).permutation(np.flatnonzero(available))
    for indices, expected in ((dev, DEV_SHA), (prior, PRIOR_SHA), (evaluation, EVAL_SHA)):
        if sha256(indices.astype("<i8").tobytes()).hexdigest() != expected:
            raise ValueError("Article sampling order changed")
    return dev, evaluation


def select(tokenizer, path: Path = PATH) -> tuple[np.ndarray, np.ndarray]:
    """Return 32 development and 77 evaluation pairs, owner first in each pair."""
    eligible = original._eligible(original._rows(path), tokenizer)
    dev, evaluation = _indices(len(eligible))
    tokens = np.asarray(eligible)
    if tokens.shape != (ELIGIBLE, BLOCKS, WIDTH) or tokens.dtype != np.int64 or np.any(tokens < 0):
        raise ValueError("Invalid eligible article tokens")
    return (
        tokens[dev].reshape(CALIBRATION // 2, 2, BLOCKS, WIDTH),
        tokens[evaluation].reshape(EVALUATION // 2, 2, BLOCKS, WIDTH),
    )
