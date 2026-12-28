"""Read the scoring key only after authenticating all saved decisions and predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import plan, registration, seal, tasks
from .capture import sha


def correct(y, predictions):
    return (y == predictions).sum(axis=-1).tolist()


def control_counts(data, key):
    answers = data["controls"]
    matches = answers == key
    return dict(
        correct=matches.sum(-1).tolist(),
        both=np.all(matches, axis=0).sum(-1).tolist(),
        letter_b=[(answers[j, 0] ^ j).sum(-1).tolist() for j in (0, 1)],
    )


def shadow_outcomes(data, key, panel, order):
    """At fixed pre-decision states compare the next possible write with keeping.

    Previously forked specialists cannot be changed by a shared write. Exclude
    them from the number of potentially exposed keys and from the old-key effect.
    """
    effects = (data["alternatives"] == key).sum(-1)
    change = effects[:, 1, :] - effects[:, 0, :]
    rows = []
    susceptible = []
    checked = plan.TRAJECTORIES.index("checked")
    for t, k in enumerate(order):
        delta = change[t]
        rows.append(
            [
                int(delta[k]),
                int(delta[susceptible].sum()),
                len(susceptible),
                int(delta[panel].sum()),
            ]
        )
        if int(data["decisions"][checked, t, 1]) != 2:
            susceptible.append(k)
    return rows


def marks(data, key, panel, order):
    idx = [plan.STUDY.index(i) for i in order]
    held = [plan.STUDY.index(i) for i in panel]
    past = data["old"] == key[idx]
    both = np.logical_and(past[:, 2], past[:, 3])
    return dict(
        panel=correct(key[held], data["panel"]) + [correct(key[held], data["bias"])],
        old=np.concatenate([past, both[:, None]], axis=1).sum(-1).tolist(),
        effects=shadow_outcomes(data, key, held, idx),
    )


def answers(primary=seal.SEAL, extra=None):
    """Both registers must match the current predictions before key access."""
    from . import large

    extra = large.SEAL if extra is None else extra
    if not primary.is_file() or not extra.is_file():
        raise FileNotFoundError("Seal the main study and the scale check before grading")
    seal.check(primary)
    if tasks.serialize(large.commitment()) != extra.read_bytes():
        raise ValueError("Unmatched scale predictions")
    original = tasks.FOLDER / "exam.json"
    expected = json.loads(tasks.MANIFEST.read_bytes())["hashes"]["exam"]
    if sha(original) != expected:
        raise ValueError("Unexpected exam key")
    key = np.asarray(json.loads(original.read_bytes()))
    if key.shape != (60, 48) or not np.isin(key, (0, 1)).all() or np.any(key.sum(axis=1) != 24):
        raise ValueError("Invalid exam key")
    return key[list(plan.STUDY)]


def assess(model, key, commitment, protocol, experiment):
    def bound(k):
        a = seal.load(model, k)
        if seal.digest(a) != experiment["hashes"][k]:
            raise ValueError("Stale or changed prediction")
        return a

    common = dict(model=model, commitment=commitment, protocol=protocol)
    main = dict(**common, controls=control_counts(bound(0), key), runs=[])
    logs = dict(**common, runs=[])
    for k, (_, _, _, panel, order) in enumerate(plan.runs(), 1):
        data = bound(k)
        main["runs"].append(marks(data, key, panel, order))
        logs["runs"].append(
            {name: data[name].tolist() for name in ("decisions", "shadow", "limits")}
        )
    return main, logs


def write(folder, name, item):
    folder.mkdir(exist_ok=True, parents=True)
    data = tasks.serialize(item)
    target = folder / name
    if target.exists() and target.read_bytes() == data:
        return
    with target.open("xb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    from . import large

    p.add_argument("--commitment", type=Path, default=seal.SEAL)
    p.add_argument("--scale", type=Path, default=large.SEAL)
    p.add_argument("--out", type=Path, default=plan.OUTPUT)
    a = p.parse_args()
    protocol = registration.check()
    key = answers(a.commitment, a.scale)
    for model in (*plan.MODELS, "large"):
        source = a.scale if model == "large" else a.commitment
        record = json.loads(source.read_bytes())
        scores, logs = assess(model, key, sha(source), protocol, record["experiments"][model])
        write(a.out, model + "-counts.json", scores)
        write(a.out, model + "-probes.json", logs)
        print("Graded", model, len(scores["runs"]), "runs")


if __name__ == "__main__":
    main()
