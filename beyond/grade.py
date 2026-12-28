"""Grade fixed trajectories after verifying every external forecast."""

import argparse
import json
from pathlib import Path
import numpy as np

from . import data, predict, analysis
from prospect import capture, plan, tasks


def counts(predictions, targets):
    # First dimension has one unedited row followed by 6 x 80 x 4 rows.
    if (
        predictions.ndim != 3
        or predictions.shape[0] != predict.ADDED + 1
        or targets.shape != (predictions.shape[2],)
    ):
        raise ValueError("Invalid answer matrix")
    init = predictions[0] == targets
    out = []
    for arm in predictions[1:].reshape(
        len(predict.ARMS), predict.RUNS, len(plan.CHECKS) - 1, *predictions.shape[1:]
    ):
        right = arm == targets
        final = right[:, -1]
        out.append(
            [
                int(init.sum()) * predict.RUNS,
                *map(int, right.sum(axis=(0, 2, 3))),
                int((final & ~init).sum()),
                int((~final & init).sum()),
                int((arm[:, -1] != predictions[0]).sum()),
            ]
        )
    return out


def partition(ab, ba, y):
    # Shape of canonical choices is history x 2 displays x question. In each
    # row the first two displays print AB. The last two print BA.
    block = np.concatenate([ab[:, :2], ba[:, :2]], axis=1)
    equal = (block == block[:, :1]).all(axis=1)
    correct = (block == y).sum(axis=1)
    starts = block[:, 0]
    how = block ^ starts[:, None, :]
    letter = (how == np.array([0, 1, 1, 0])[None, :, None]).all(axis=1)
    row = (how == np.array([0, 1, 0, 1])[None, :, None]).all(axis=1)
    mixed = ~(equal | letter | row)
    return [
        int(t.sum())
        for t in (
            equal & (correct == 4),
            equal & (correct == 0),
            letter,
            row,
            mixed,
            correct * mixed,
        )
    ]


def switches(preds, y):
    result = {}
    for k, name in enumerate(("base", *predict.ARMS)):
        sel = (
            slice(0, 1)
            if not k
            else slice(4 + (k - 1) * predict.RUNS * 4, 1 + k * predict.RUNS * 4, 4)
        )
        row = partition(preds["AB"][sel], preds["BA"][sel], y)
        result[name] = [v * (predict.RUNS if k == 0 else 1) for v in row]
    return result


def grade(model, manifest):
    meta = manifest["models"][model]["info"]
    result = {
        tag: {code: {"single": [], "consensus": []} for code in predict.MEASURES}
        for tag in predict.ARMS
    }
    behavior = {tag: [] for tag in ("base", *predict.ARMS)}
    for index, subject in enumerate(data.subjects()):
        preds = predict.read(model, subject, meta)
        if predict.seal.digest(preds) != manifest["models"][model]["hashes"][index]:
            raise ValueError("Changed answers")
        target = np.asarray(data.read(subject, "truth"))
        for name, row in switches(preds, target[:, 0]).items():
            behavior[name].append(row)
        for code in predict.MEASURES:
            y = target[:, 1 if code == "ABCD" else 0]
            if not (0 <= y.min() and y.max() < len(code.strip("*"))):
                raise ValueError("Invalid label")
            for rule, block in (
                ("single", slice(None, -1)),
                ("consensus", slice(-1, None)),
            ):
                values = counts(preds[code][:, block, :], y)
                for name, entry in zip(predict.ARMS, values, strict=True):
                    result[name][code][rule].append(entry)
    return result, behavior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/beyond"))
    p.add_argument("--commitment", type=Path, default=predict.COMMITMENT)
    args = p.parse_args()
    predict.verify(args.commitment)
    manifest = json.loads(args.commitment.read_bytes())
    for name in plan.MODELS:
        result, behavior = grade(name, manifest)
        record = dict(
            model=name,
            commitment=capture.sha(args.commitment),
            subjects=data.subjects(),
            counts=result,
            summary=analysis.aggregate(result),
            patterns=behavior,
            responses=analysis.behavior(behavior, result),
        )
        data.save(args.out / (name + ".json"), tasks.serialize(record))
        for arm in predict.ARMS:
            print(
                name,
                arm,
                {
                    code: record["summary"][arm][code]["single"]["end"]["delta"]
                    for code in predict.MEASURES
                },
            )


if __name__ == "__main__":
    main()
