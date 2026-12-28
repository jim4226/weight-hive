"""Make public counts for the secondary study, only after checking three commitments."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import capture, grade, large, paired_predict, paired_summary, plan, seal, tasks
from .paired_plan import MODELS, POLICIES, SEAL


def counts(data, key, run):
    _, _, j, panel, order = run
    y = key[[plan.STUDY.index(i) for i in panel]]
    other = key[[plan.STUDY.index(i) for i in order]]
    raw = data["panel"] == y
    terminal = data["terminal"] == other
    transitions = []
    for k in range(len(POLICIES)):
        prior = raw[k, 0].sum(0)
        final = raw[k, -1].sum(0)
        transitions.append(
            np.bincount((3 * prior + final).ravel().astype(int), minlength=9).tolist()
        )
    voter = POLICIES.index("distill")
    teacher = data["direction"][voter, 0]
    agreement = data["panel"][voter, [0, 4]] == teacher
    split = []
    for status in (0, 1):
        mask = (teacher == y) == status
        split.append([int(mask.sum())] + (agreement & mask).sum((1, 2, 3)).tolist())
    return dict(
        scheduled=raw[:, :, j].sum(-1).tolist(),
        display_pair=raw.sum((2, 4)).tolist(),
        contrast=(data["direction"] == y).sum(-1).tolist(),
        returning=terminal[:, j].sum(-1).tolist(),
        back=(terminal.sum((1, 3))).tolist(),
        hybrids=(data["hybrid"] == y).sum((2, 3, 4)).tolist(),
        transition=transitions,
        teacher=split,
        decisions=data["decisions"].tolist(),
    )


def grade_one(model, key, proof, original, commitment, first):
    rows = []
    for k, run in enumerate(plan.runs(), 1):
        saved = paired_predict.unpack(model, k)
        if proof[k - 1] != seal.digest(saved):
            raise ValueError("Inconsistent paired predictions")
        rows.append(counts(saved, key, run))
    record = dict(model=model, commitment=commitment, source=first, runs=rows)
    return record, paired_summary.aggregate(record, original)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commitment", type=Path, default=SEAL)
    p.add_argument("--primary", type=Path, default=seal.SEAL)
    p.add_argument("--large", type=Path, default=large.SEAL)
    p.add_argument("--out", type=Path, default=plan.OUTPUT)
    a = p.parse_args()
    secondary = paired_predict.build()
    if tasks.serialize(secondary) != a.commitment.read_bytes():
        raise ValueError("Commit the paired predictions first")
    key = grade.answers(a.primary, a.large)
    for model in MODELS:
        src = a.out / (model + "-counts.json")
        original = json.loads(src.read_bytes())
        which = a.large if model == "large" else a.primary
        if original["commitment"] != capture.sha(which):
            raise ValueError("Mismatched primary run")
        counts_by_task, summary = grade_one(
            model,
            key,
            secondary["experiments"][model],
            original,
            capture.sha(a.commitment),
            capture.sha(src),
        )
        grade.write(a.out, model + "-paired-counts.json", counts_by_task)
        grade.write(a.out, model + "-paired-stats.json", summary)
        print("Paired agreement and transfer", model, summary["delta"]["distill"])


if __name__ == "__main__":
    main()
