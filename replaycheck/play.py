"""Policy execution on practice views only. One parent per arm, no outcome input."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from prospect import stream
from prospect.edit import propose
from . import design as d


@dataclass
class Record:
    before: np.ndarray
    candidate: np.ndarray
    row: list


@lru_cache(maxsize=2)
def banks(fold, seed):
    order = d.schedule(fold, seed)[1]
    return [d.priority(fold, seed, order[:t]) for t in range(len(order))]


def run(arm, fold, seed, order, j, x, y, voter, limit, rate):
    """Produce a history. Only original receives extra OFFLINE diagnostic decisions.

    The first ten fields match prospect.stream.Record.row. Two change diagnostics
    and the old audit on the other rule are appended on original histories.
    """
    if arm not in d.ARMS or order != d.schedule(fold, seed)[1]:
        raise ValueError("Wrong trajectory")
    if not set(order) == set(x) == set(y):
        raise ValueError("Panel data reached the controller")
    if any(
        x[key].x.shape[:2] != (2, 48) or x[key].score.shape != (2, 48) or y[key].shape != (48,)
        for key in order
    ):
        raise ValueError("Expected practice data only")
    parent = np.zeros(x[order[0]].x.shape[-1], dtype="float64")
    protected = {}
    history = []
    for t, (i, ranks) in enumerate(zip(order, banks(fold, seed), strict=True)):
        candidate = propose(x[i].part(slice(0, d.SIZE)), y[i][: d.SIZE], parent, j, limit)
        samples = d.samples(ranks, protected)

        def check(start, pairs):
            return stream.check(i, start, x, y, parent, candidate, protected, pairs, j)

        probe = check(16, samples[0])
        vote = voter.choose(parent, probe.scores())
        audit = check(32, samples[int(arm == "exposed")])
        take = audit.accept(vote)
        if arm == "random" and vote == d.SHARE and audit.new_edit > audit.new_parent:
            take = int(t == len(protected) or d.coin(fold, seed, t, rate))
        row = [vote, take, *vars(probe).values(), *vars(audit).values()]
        if arm == "original":
            # The outcome of these additional computations never enters a vote.
            for pairs in samples[1:]:
                shadow = check(32, pairs)
                row.extend((shadow.past_parent, shadow.past_edit))
        history.append(Record(parent, candidate, list(map(int, row))))
        if take == d.SHARE:
            parent = candidate
        elif take == d.FORK:
            protected[i] = candidate
    return history
