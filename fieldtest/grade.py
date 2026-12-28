"""Read the held-out labels only after all model predictions are committed."""

from __future__ import annotations

import argparse

import numpy as np

from prospect import tasks

from . import data, engine, report, run


def counts(record, y, labels, overlap):
    keys = record["order"]
    hold = run.held_ids(record["fold"])
    practiced = np.unique(labels[keys])
    seen = np.isin(y[hold], practiced)
    for key in ("seen", "unseen"):
        overlap[key]["n"] += int((seen if key == "seen" else ~seen).sum())
    arms = {}
    for name, arm in record["policies"].items():
        new = np.asarray(arm["new"]) == y[hold][None, None, :, :]
        end = np.asarray(arm["end"]) == y[keys][None, :, :]
        if name in ("base", "checked"):
            overlap["seen"][name] += int(new[0, -1][seen].sum())
            overlap["unseen"][name] += int(new[0, -1][~seen].sum())
        arms[name] = {
            "new": new.sum(-1).tolist(),
            "end": end.sum(-1).tolist(),
            "trace": arm["trace"],
        }
    return {
        "fold": record["fold"],
        "seed": record["seed"],
        "order": keys,
        "policies": arms,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="compare with the released counts"
    )
    args = cli.parse_args()
    run.require_seal()
    stamp = run.check()
    labels = np.asarray(data.load("practice"))
    y = np.asarray(data.load("grade"))
    if labels.shape != (16, 48) or y.shape != (16, 32):
        raise ValueError("Wrong answer sizes")

    def save(name, obj):
        buf = tasks.serialize(obj)
        if args.check:
            if (run.PUBLIC / name).read_bytes() != buf:
                raise ValueError("Grade disagrees with release: " + name)
        else:
            run.write_once(run.OUT / name, buf)

    physical, totals = {}, {}
    for model in run.MODELS:
        totals[model] = {
            k: {"n": 0, "checked": 0, "base": 0} for k in ("seen", "unseen")
        }
        records = []
        for fold, seed, order in engine.schedules():
            raw = run.load_prediction(model, stamp, fold, seed, order)
            records.append(counts(raw, y, labels, totals[model]))
            physical[model] = raw["physical"]
        summary = report.summarize(records)
        save(model + ".json", {"records": records, "summary": summary})
        print(model, "transfer", summary["checked"]["new_vs_base"][0])
        print(model, "return", summary["checked"]["end_vs_base"][0])
    save("physical.json", physical)
    save("overlap.json", totals)


if __name__ == "__main__":
    main()
