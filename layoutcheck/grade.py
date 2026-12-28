"""Grade only the sealed checked-policy predictions, using the original study key."""

from __future__ import annotations

import numpy as np

from prospect import grade as study
from prospect import plan

from . import run, stats


def record(forecasts, key, panel, order):
    """Reduce one matched trajectory to correct counts, decisions and pair differences."""
    held = key[[plan.STUDY.index(i) for i in panel]]
    seen = key[[plan.STUDY.index(i) for i in order]]
    modes, pairs = {}, {}
    for tag, data in forecasts.items():
        modes[tag] = {
            "panel": study.correct(held, data["panel"]),
            "return": study.correct(seen, data["old"][2]),
            "votes": data["decisions"][:, 0].tolist(),
            "actions": data["decisions"][:, 1].tolist(),
        }
    for name, (first, second) in stats.PAIRS.items():
        a, b = forecasts[first], forecasts[second]
        pairs[name] = {
            "initial": np.count_nonzero(a["panel"][0] != b["panel"][0], axis=-1).tolist(),
            "final": np.count_nonzero(a["panel"][-1] != b["panel"][-1], axis=-1).tolist(),
            "returns": np.count_nonzero(a["old"][2] != b["old"][2], axis=-1).tolist(),
        }
    return {"modes": modes, "pairs": pairs}


def grade():
    seal = run.verify()
    protocol = stats.sha(run.LOCK)
    reference = stats.original()
    key = study.answers()
    rows = []
    for k, (_, _, _, panel, order) in enumerate(stats.RUNS, 1):
        forecasts = {name: run.load(name, k) for name in stats.MODES}
        rows.append(record(forecasts, key, panel, order))
    if stats.sha(run.SEAL) != seal or stats.sha(run.LOCK) != protocol:
        raise ValueError("Protocol or prediction commitment changed during grading")
    counts = {
        "protocol": protocol,
        "commitment": seal,
        "original_release": stats.ORIGINAL,
        "runs": rows,
    }
    summary = stats.scores(counts, reference)
    study.write(run.OUT, "counts.json", counts)
    study.write(run.OUT, "summary.json", summary)
    for mode, result in summary["modes"].items():
        print(mode, "panel gain", result["gain"], "return accuracy", result["return"])
    for name, result in summary["pairs"].items():
        print(name, result)


if __name__ == "__main__":
    grade()
