"""Small per-topic output heads. Only feature sums and counts survive feedback."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .compare import ACTIVE, WIDTH, unit
from .online import BLOCK, Parent
from .online_data import GROUPS, LABELS


@dataclass
class Head:
    name: str
    start: int
    original: np.ndarray
    sums: np.ndarray
    counts: np.ndarray

    @classmethod
    def create(cls, name, start, original):
        return cls(name, start, original, np.zeros_like(original, dtype=np.float32),
                   np.zeros(WIDTH, dtype=np.uint32))

    def rows(self):
        rows = self.original.copy()
        changed = self.counts > 0
        if changed.any():
            rows[changed] = unit(self.original[changed]+unit(self.sums[changed]))
        return rows

    def __call__(self, vectors):
        return vectors @ self.rows().T

    def learn(self, vectors, labels):
        for i in range(WIDTH):
            mask = labels == self.start+i
            if mask.any():
                self.sums[i] += vectors[mask].sum(0)
                self.counts[i] += int(mask.sum())

    @property
    def nbytes(self):
        return self.sums.nbytes + self.counts.nbytes


class Heads:
    """A private copy-on-update output layer with four individually callable tools.

    begin() returns answers and retains one pending block of vectors. finish()
    accepts only one boolean per answer. discard() drops the pending block.
    Labels for the privileged reference bypass this API in the evaluation script.
    """
    def __init__(self, parent: Parent, *, guard=False, labels=LABELS, groups=GROUPS):
        if (len(set(labels)) != len(LABELS) or len(labels) != len(LABELS)
                or len(groups) != len(GROUPS) or len(set(groups)) != len(GROUPS)):
            raise ValueError("need 20 unique labels and four unique group names")
        self.groups = tuple(groups)
        self.labels = tuple(labels)
        self.parent = parent
        self.guard = guard
        self.tools = {name: Head.create(name, i*WIDTH, parent.prototypes[i*WIDTH:(i+1)*WIDTH])
                      for i, name in enumerate(self.groups)}
        self.pending = None

    def _check(self, vectors):
        if (vectors.ndim != 2 or vectors.shape[1] != self.parent.prototypes.shape[1]
                or not len(vectors) or not np.isfinite(vectors).all()):
            raise ValueError("invalid input features")

    def call(self, name, vectors):
        """Call exactly one topic given its name. Its answer is local to four labels."""
        self._check(vectors)
        if name not in self.tools:
            raise ValueError("unknown topic")
        head = self.tools[name]
        return head(vectors).argmax(1) + head.start

    def scores(self, vectors):
        self._check(vectors)
        columns = [self.tools[name](vectors) for name in self.groups]
        columns.append(vectors @ self.parent.prototypes[ACTIVE:].T)
        return np.hstack(columns)

    def initial(self, vectors):
        self._check(vectors)
        return (vectors @ self.parent.prototypes.T).argmax(1)

    def predict(self, vectors):
        if not self.guard:
            return self.scores(vectors).argmax(1)
        # Retain every out-of-scope answer, including its mistakes.
        answer = self.initial(vectors)
        open_rows = answer < ACTIVE
        if open_rows.any():
            answer[open_rows] = self.scores(vectors[open_rows]).argmax(1)
        return answer

    def begin(self, vectors):
        if self.pending is not None:
            raise RuntimeError("close the previous block first")
        if len(vectors) > BLOCK:
            raise ValueError("split blocks larger than 32")
        out = self.predict(vectors)
        self.pending = (vectors.copy(), out.copy())
        return out

    def finish(self, accepted):
        if self.pending is None:
            raise RuntimeError("no pending guesses")
        vectors, answers = self.pending
        mask = np.asarray(accepted)
        if mask.dtype != np.bool_ or mask.shape != answers.shape:
            raise ValueError("one boolean per prediction required")
        keep = mask & (answers < ACTIVE)
        self._write(vectors[keep], answers[keep])
        self.discard()

    def _write(self, vectors, labels):
        for head in self.tools.values():
            head.learn(vectors, labels)

    def discard(self):
        self.pending = None

    def reset(self):
        self.discard()
        for head in self.tools.values():
            head.sums.fill(0)
            head.counts.fill(0)

    @property
    def nbytes(self):
        return sum(h.nbytes for h in self.tools.values())

    def describe(self):
        return {name:{self.labels[tool.start+i]:int(n) for i,n in enumerate(tool.counts)}
                for name, tool in self.tools.items()}
