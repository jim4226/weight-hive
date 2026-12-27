"""Keep the first answer while a new specialist earns a slot. No query labels."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import numpy as np

from direct.core import JOBS, N, unit, require_finite
from routing.policy import Support

SIZE = 16
TRIGGER = 3


@dataclass
class Slot:
    pair: tuple[int, int]
    born: int
    uses: list[int] = field(default_factory=list)


class Bank:
    """A bounded prefix-only ledger. Visit IDs in memory are zero-based."""

    def __init__(self, *, keep_visits=True):
        self.keep_visits = keep_visits
        self.count = Counter()
        self.number = {}
        self.tools = []
        self.age = 0

    def step(self, top, runner):
        if not (0 <= top < 2 * JOBS and 0 <= runner < 2 * JOBS and top != runner):
            raise ValueError("Expected two different valid classes")
        key = tuple(sorted((int(top), int(runner))))
        slot = self.number.get(key, -1)
        if slot >= 0 and self.keep_visits:
            self.tools[slot].uses.append(self.age)
        self.age += 1
        self.count[key] += 1
        if self.count[key] == TRIGGER and len(self.tools) < SIZE:
            self.number[key] = len(self.tools)
            self.tools.append(Slot(key, self.age))
        return slot


def routes(chooser, features):
    require_finite(features)
    # Use the same contraction for a single call and a batched replay. BLAS
    # GEMV and GEMM may sum in different orders on equal-score candidates.
    x = unit(features - chooser.center)
    scores = np.einsum("qd,cd->qc", x, chooser.prototypes, optimize=False)
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    nearest = np.einsum("qd,cd->qc", x, chooser.references, optimize=False)
    votes = chooser.labels[nearest.argmax(axis=1)]
    return np.column_stack([ids, votes])


def allocate(decisions):
    bank = Bank()
    slots = np.asarray([bank.step(a, b) for a, b, _ in decisions], dtype=int)
    return bank.tools, slots


def evidence(table, pair, slot):
    """Use the original 4 key + 12 practice rows for each competing class."""
    if len(pair) != 2 or not 0 <= pair[0] < pair[1] < len(table) * 2:
        raise ValueError("Expected ordered IDs")
    keys, gate = [], []
    for choice, label in enumerate(pair):
        records = table[label // 2]
        for out, rows in [(keys, records[:N]), (gate, records[N:])]:
            out.extend((i, q, choice) for i, q, y in rows if y == label % 2)
    if len(keys) != N or len(gate) != 24 or len({i for i, _, _ in keys + gate}) != 32:
        raise ValueError("Missing original evidence")
    np.random.default_rng(9010 + slot).shuffle(keys)
    return keys + gate


def training(machine, labels, rows, slot):
    """Only the original support enters proposal generation and acceptance."""
    x = machine.features([r[1] for r in rows], labels)
    state = dict(
        d=machine.d, eps=machine.eps, z=x.z, residual=x.residual, accepted=np.zeros(N, dtype=int)
    )
    api = Support.make(state, rows)
    steps, edit = api.write(machine, slot, False)
    if not np.array_equal(edit, api.replay(steps)[0]):
        raise ValueError("Gate disagrees with replay")
    return api, {**state, "steps": steps, "writer": edit}


def prefer(caller, runner, memory, challenger):
    """An override needs a second vote from the nearest individual example."""
    if challenger not in (caller, runner):
        raise ValueError("Unexpected choice outside the pair")
    return runner if memory == runner == challenger else caller
