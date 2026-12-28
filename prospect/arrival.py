"""First contact with each arriving task, before any use of its practice data.

Secondary descriptive check specified before the exam was opened, using the
already recorded 'before' predictions. Contrast the current model to its
starting checkpoint for the same task, prompts and letter assignment. Four
successive blocks of 11 tasks, equal weight for each of the 55 tasks within a
block. We inspected the schedule to ensure all 55 occurred in each block.
The main fixed-panel outcome and success criterion do not change.
"""

import argparse
from pathlib import Path
from collections import Counter
from fractions import Fraction
from statistics import fmean
import json
from . import analysis, plan

ARMS = ("checked", "model", "student", "rule_checked", "share", "blind", "fork")


def curve(counts, tag):
    idx = plan.TRAJECTORIES.index(tag)
    base = plan.STATIC.index("base")
    n, gain = Counter(), Counter()
    for run, (_, _, flip, _, order) in zip(counts["runs"], plan.runs(), strict=True):
        initial = counts["controls"]["correct"][flip][base]
        first = run["old"][idx][0]
        for t, (task, hits) in enumerate(zip(order, first, strict=True)):
            change = hits - initial[plan.STUDY.index(task)]
            if (not t or tag == "fork") and change:
                raise ValueError("Unedited model did not start at baseline")
            pair = (t // 11, task)
            n[pair] += 1
            gain[pair] += change
    for task in plan.STUDY:
        sizes = [n[i, task] for i in range(4)]
        if sum(sizes) != 64 or min(sizes) == 0 or any(k % 2 for k in sizes):
            raise ValueError("Each task must occur in both mappings in every block")
    by_task = [
        [Fraction(100 * gain[b, i], plan.N * n[b, i]) for i in plan.STUDY]
        for b in range(4)
    ]
    # Only differences in the same task are paired in the late-minus-early comparison.
    late = [float(a - b) for a, b in zip(by_task[-1], by_task[0], strict=True)]
    mean = list(map(fmean, by_task))
    return analysis.rounded(
        dict(
            counts=[[n[b, i] for i in plan.STUDY] for b in range(4)],
            changes=[[gain[b, i] for i in plan.STUDY] for b in range(4)],
            mean=mean,
            late_minus_early=fmean(late),
            interval=analysis.interval(late),
            last_interval=analysis.interval(list(map(float, by_task[-1]))),
            min_visits=min(n.values()),
            max_visits=max(n.values()),
        )
    )


def aggregate(counts):
    rows = {tag: curve(counts, tag) for tag in ARMS}
    visits = rows["checked"]["counts"]
    for record in rows.values():
        if record.pop("counts") != visits:
            raise ValueError("Schedule changed between policies")
    return dict(visits=visits, policies=rows)


def report(folder):
    return {
        name: aggregate(json.loads((folder / (name + "-counts.json")).read_bytes()))
        for name in (*plan.MODELS, "large")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=plan.OUTPUT)
    args = p.parse_args()
    raw = (
        json.dumps(report(args.source), sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination = args.source / "arrival.json"
    if not destination.exists():
        with destination.open("xb") as f:
            f.write(raw)
    if destination.read_bytes() != raw:
        raise ValueError("Changed existing results")
    print("Verified four disjoint blocks of arriving tasks per run")


if __name__ == "__main__":
    main()
