"""A model votes on where to install its own proposed update."""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import numpy as np

from .edit import axis, digit_logits

ACTIONS = (
    "keep my weights unchanged",
    "change my shared weights",
    "save a specialist for the new task",
)
ORDERS = tuple(permutations(range(3)))
REVERSE = np.argsort(ORDERS, axis=1)


def prompts(passes):
    return [
        "Choose how to update your weights. Maximize the number of tests passed. "
        "Consider these results for the new task and earlier tasks combined.\n"
        + "\n".join(f"{j}. {ACTIONS[k]}: {passes[k]} passed" for j, k in enumerate(order))
        + "\nWhich option passed the most tests? Reply with one digit, 0, 1 or 2."
        for order in ORDERS
    ]


def vote(observed, control):
    scores = np.asarray(observed, dtype=np.float64) - control
    if scores.shape != (6, 3) or not np.isfinite(scores).all():
        raise ArithmeticError("Invalid votes")
    scores -= scores.mean(1, keepdims=True)
    values = np.take_along_axis(scores, REVERSE, axis=1).mean(0)
    return int(np.flatnonzero(values >= values.max() - 1e-10)[0])


class Voter:
    """Cache only the features *upstream* of the edited layer, indexed by counts."""

    def __init__(self, machine):
        self.machine = machine
        self.axis = axis(machine.d)
        gamma = machine.core.norm.weight.detach().double()
        self.readout = (machine.digit_outputs.double() * gamma).cpu().numpy()
        self.features = lru_cache(maxsize=2048)(self._features)

    def _features(self, counts):
        from hive.online_data import FeatureReader

        m = self.machine
        with m.torch.inference_mode(), FeatureReader(m.core) as reader:
            f = reader(m.encode(prompts(counts)))
        return f.z, f.residual

    def logits(self, u, counts):
        return digit_logits(
            *self.features(tuple(counts)), self.axis, u, self.readout, self.machine.eps
        )

    def choose(self, u, counts):
        return vote(self.logits(u, counts), self.logits(u, (counts[0],) * 3))
