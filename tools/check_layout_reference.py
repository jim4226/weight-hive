"""Replay archived votes on the original feature layout before testing new layouts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layoutcheck import run
from prospect import large, plan, predict, scale, seal, tasks
from prospect.edit import axis


class Recorded:
    def __init__(self, decisions):
        self.rows = iter(decisions)

    def choose(self, u, counts):
        vote, _, pre, post, prev, alt, *_ = map(int, next(self.rows))
        if tuple(counts) != (pre + prev, post + alt, post + prev):
            raise ValueError("Different probe scores under original layout")
        return vote


def main():
    saved = json.loads(large.SEAL.read_bytes())["experiments"]["large"]
    base = seal.load("large", 0)
    if (
        seal.digest(base) != saved["hashes"][0]
        or large.fingerprint() != saved["source"]
    ):
        raise ValueError("Unexpected original features")
    row = scale.read(plan.STUDY[0])
    constants = SimpleNamespace(d=row["d"], eps=float(row["eps"]))
    limit = 0.02 * float(base["norm"]) / np.linalg.norm(axis(constants.d))
    x, q = predict.bank(scale, constants)
    y = {
        i: np.asarray(b)
        for i, b in enumerate(tasks.load("practice"))
        if i in plan.STUDY
    }
    n = 0
    for k, spec in enumerate(plan.runs(), 1):
        truth = run.original(k)
        output = run.episode(spec, x, y, q, limit, Recorded(truth["decisions"]))
        for field, value in output.items():
            if not np.array_equal(value, truth[field]):
                raise ValueError(f"Run {k} field {field} differs")
        n += 1
    print(
        "Matched all probes, actions and predictions using recorded votes across",
        n,
        "runs.",
    )


if __name__ == "__main__":
    main()
