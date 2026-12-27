"""Evaluate tool selection from frozen model calls. This stage is the first to score truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from hive.intent_data import digest
from hive.evaluate import csv_out
from .collect import options, setup, read_input, GROUP
from .policy import WIDTH, GENERAL, choose, calls


def verify(cache, count, pairs, base, oncall):
    """Each input chunk and all physical calls were recorded before scoring."""

    def read(name):
        return json.loads((cache / name).read_bytes())

    if read("environment.json") != setup(cache, oncall, pairs, base):
        raise ValueError("Recording environment changed")
    files = ["first.npz"] + [f"order{o}-{i:04}.npz" for o in (0, 1) for i in range(0, count, GROUP)]
    checks = {k: digest(cache / k) for k in files}
    if checks != read("choices.json"):
        raise ValueError("Different caller scores")
    for j in range(GENERAL):
        k = f"tool-{j:02}.npz"
        checks[k] = digest(cache / k)
    if checks != read("complete.json"):
        raise ValueError("Changed live tool calls")
    return read_input(cache, count)


def fetch_answers(cache, selected, pairs, n):
    # Each physical call contributes one output from each weight configuration.
    result = np.full((n, WIDTH, 2), -1, dtype=np.int64)
    for slot, idx in enumerate(calls(selected)):
        with np.load(cache / f"tool-{slot:02}.npz", allow_pickle=False) as raw:
            margins = raw["margins"]
            if (
                not bool(raw["restored"])
                or not np.array_equal(idx, raw["positions"])
                or margins.shape != (len(idx), 2)
                or not np.isfinite(margins).all()
            ):
                raise ValueError("Inconsistent live comparison")
            result[idx, slot] = np.where(margins > 0, pairs[slot][1], pairs[slot][0])
    return result


def summarize(pairs, first, selected, out, targets):
    n = len(targets)
    if not (targets.shape == (n,) and first.shape == (n,) and out.shape == (n, WIDTH, 2)):
        raise ValueError("Bad scoring dimensions")
    pair = np.array([*pairs, (-1, -1)], dtype=np.int64)
    covered = np.isin(targets, pair[:GENERAL])
    baseline = first == targets
    methods = {}
    for key, ids in {
        "caller": np.full(n, GENERAL),
        **selected,
        "unedited": selected["agree"],
    }.items():
        takes = ids != GENERAL
        use = out[np.arange(n), ids, int(key != "unedited")]
        candidates = pair[ids]
        if np.any(takes & ~np.any(candidates == use[:, None], axis=1)):
            raise ValueError("Output outside the chosen pair")
        right = np.where(takes, use, first) == targets
        found = np.any(candidates == targets[:, None], axis=1)
        methods[key] = dict(
            correct=int(right.sum()),
            calls=int(takes.sum()),
            fixed=int((right & ~baseline).sum()),
            broken=int((~right & baseline).sum()),
            contains=int(found.sum()),
            repairable=int((found & ~baseline).sum()),
            outside=int((takes & ~covered).sum()),
        )
    total = methods["agree"]["correct"]
    passed = total >= int(baseline.sum()) + 11 and total > max(
        methods[k]["correct"] for k in ("checked", "unedited")
    )
    return dict(
        cases=n,
        covered=int(covered.sum()),
        raw_agreement=int((selected["raw0"] == selected["raw1"]).sum()),
        cal_agreement=int((selected["cal0"] == selected["cal1"]).sum()),
        passed=passed,
        methods=methods,
    )


def run(root, direct, routing, oncall, cache, dest):
    if dest.exists():
        raise FileExistsError("Choose an unused destination")
    _, _, held, pairs, base = options(root, direct, routing, oncall)
    first, values = verify(cache, len(held), pairs, base, oncall)
    selected = choose(values, first, pairs)
    out = fetch_answers(cache, selected, pairs, len(held))
    truth = np.array([y for _, _, y in held])
    report = summarize(pairs, first[:, 0], selected, out, truth)
    primary = [
        dict(row=rid, target=y, caller=int(a), runner=int(b), memory=int(c))
        for (rid, _, y), (a, b, c) in zip(held, first, strict=True)
    ]
    letters = [
        dict(order=o, row=rid, **{f"s{j}": float(x) for j, x in enumerate(vec)})
        for o in (0, 1)
        for rid, vec in zip([-1] + [r["row"] for r in primary], values[o], strict=True)
    ]
    answers = [
        dict(row=primary[i]["row"], slot=j, unedited=int(out[i, j, 0]), edited=int(out[i, j, 1]))
        for i, j in zip(*np.where(out[:, :, 0] >= 0), strict=True)
    ]
    dest.mkdir(parents=True)
    csv_out(dest / "predictions.csv", primary)
    csv_out(dest / "logits.csv", letters)
    if answers:
        csv_out(dest / "calls.csv", answers)
    else:
        (dest / "calls.csv").write_bytes(b"row,slot,unedited,edited\n")
    (dest / "summary.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    print("Distinct paired specialist evaluations", len(answers))
    print(
        "Covered",
        report["covered"],
        "out of",
        report["cases"],
        "Primary criterion met",
        report["passed"],
    )
    for k, v in report["methods"].items():
        print(
            k,
            v["correct"],
            "correct",
            v["calls"],
            "calls",
            v["fixed"],
            "fixes",
            v["broken"],
            "losses",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    for k in ("direct", "routing", "oncall", "cache"):
        cli.add_argument(
            "--" + k, type=Path, default=Path("cache") / ("choice" if k == "cache" else k)
        )
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    run(a.assets, a.direct, a.routing, a.oncall, a.cache, a.out)
