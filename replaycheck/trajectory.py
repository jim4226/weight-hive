"""Count sustained transfer on untouched keys from the integer logs alone.

This descriptive diagnostic tests strict progress at 10, 20 and 30 arrivals.
Each row has one 336-question panel whose seven keys are never seen as tasks
during this history. Orders and option mappings reuse the same questions.
"""

import argparse
import gzip
import json
from math import isclose
from pathlib import Path


def trajectory(rows, scores):
    blocks = scores["panel"]
    if len(rows) != 30 or len(scores["tasks"]) != 30 or len(blocks) != 4:
        raise ValueError("Incorrect history length")
    if any(len(p) != 7 or not all(0 <= v <= 48 for v in p) for p in blocks):
        raise ValueError("Impossible untouched scores")
    totals = [sum(p) for p in blocks]
    current = totals[0]
    for t, (decision, task) in enumerate(zip(rows, scores["tasks"], strict=True), 1):
        if decision[1] not in (0, 1, 2):
            raise ValueError("Undefined action")
        if decision[1] == 1:
            current += task[3]
        if t % 10 == 0 and current != totals[t // 10]:
            raise ValueError("Panel change does not match the shared edits")
    return totals


def strict(values):
    return all(a < b for a, b in zip(values, values[1:]))


def summarize(paths):
    if len(paths) == 0 or len(paths) % 2:
        raise ValueError("Requires paired mappings")
    groups = list(zip(paths[::2], paths[1::2], strict=True))
    change = [p[-1] - p[0] for p in paths]
    return dict(
        histories=len(paths),
        mappings_per_order=2,
        improved=sum(x > 0 for x in change),
        unchanged=sum(x == 0 for x in change),
        declined=sum(x < 0 for x in change),
        improved_every_interval=sum(map(strict, paths)),
        improved_in_both=sum(a[-1] > a[0] and b[-1] > b[0] for a, b in groups),
        improved_every_interval_in_both=sum(strict(a) and strict(b) for a, b in groups),
        panel_accuracy=[round(100 * sum(s) / (336 * len(paths)), 6)
                        for s in zip(*paths, strict=True)],
    )


def collect(root):
    stats = json.loads((root / "summary.json").read_bytes())["models"]
    results = {}
    for model in ("large", "qwen", "smol"):
        def load(tag):
            return json.loads(gzip.decompress((root / f"{model}-{tag}.json.gz").read_bytes()))

        decisions, scores = load("decisions"), load("counts")
        if len(decisions) != 296 or len(scores) != 296:
            raise ValueError("Unexpected number of histories")
        results[model] = {}
        for i, name in enumerate(("original", "exposed", "random")):
            paths = [trajectory(log["rows"][i], block[i])
                     for log, block in zip(decisions, scores, strict=True)]
            report = summarize(paths)
            check = stats[model]["arms"][name]["panel"]
            if any(not isclose(a, b, abs_tol=1.e-6)
                   for a, b in zip(report["panel_accuracy"], check, strict=True)):
                raise ValueError("Inconsistent panel means")
            results[model][name] = report
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/replaycheck"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = collect(args.root)
    dest = args.root / "trajectories.json"
    raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    if args.write and not dest.exists():
        with dest.open("xb") as stream:
            stream.write(raw)
    if dest.read_bytes() != raw:
        raise ValueError("Unexpected trajectories")
    for model, record in data.items():
        for name, r in record.items():
            print(model, name, r["improved"], "finished higher,",
                  r["improved_every_interval"], "rose at each checkpoint,",
                  r["improved_every_interval_in_both"], "orders in both mappings")


if __name__ == "__main__":
    main()
