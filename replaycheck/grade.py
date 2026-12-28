"""Only the scorer sees validation answers. It verifies all three archives first."""

from __future__ import annotations
import json
import numpy as np

from . import design as d, sources, predict, seal


def measure(pred, log, panel, order, j, y):
    """Use observed per-key snapshots, including forks. No oracle change of policy."""
    a = np.unpackbits(pred, axis=-1)
    if a.shape != (2, d.N, 2, d.FAMILIES, d.TEST):
        raise ValueError("Invalid packed responses")
    marks = (a == y).sum(-1)
    # Index of the currently shared parent and the archived fork for each key.
    parent = (0, 0)
    protected = {}
    snapshots = []
    checkpoints = []
    for t, (i, row) in enumerate(zip(order, log, strict=True)):
        if not np.array_equal(a[:, t, 0], a[:, parent[0], parent[1]]):
            raise ValueError("Earlier parent not restored in archive")
        exposed = [k for k in order[:t] if k not in protected]
        delta = marks[j, t, 1] - marks[j, t, 0]
        snapshots.append(
            [
                marks[j, t, 0, i],
                marks[j, t, 1, i],
                delta[exposed].sum(),
                delta[list(panel)].sum(),
                int((delta[exposed] < 0).sum()),
                int((delta[exposed] > 0).sum()),
            ]
        )
        if row[1] == d.SHARE:
            parent = t, 1
        elif row[1] == d.FORK:
            protected[i] = t, 1
        if (t + 1) % 10 == 0:
            checkpoints.append(marks[j, *parent, list(panel)].tolist())

    episodes = []
    for i, counts in zip(order, snapshots, strict=True):
        t, v = protected.get(i, parent)
        episodes.append(
            list(
                map(
                    int,
                    [
                        *counts,
                        marks[j, t, v, i],
                        marks[j, 0, 0, i],
                        marks[1 - j, t, v, i],
                        marks[1 - j, 0, 0, i],
                    ],
                )
            )
        )
    return dict(tasks=episodes, panel=[marks[j, 0, 0, list(panel)].tolist(), *checkpoints])


def score_path(m):
    return d.OUT / (m + "-counts.json.gz")


def grade(m, y):
    stamp = predict.fingerprint(m)
    records = []
    logs = seal.read_log(m)
    for k, (_, _, j, panel, order) in enumerate(d.runs()):
        a = predict.load(m, k, stamp)
        if seal.content(a) != logs[k]["sha256"]:
            raise ValueError("Modified predictions")
        records.append(
            [
                measure(p, r, panel, order, j, y)
                for p, r in zip(a["answers"], a["rows"], strict=True)
            ]
        )
    path = score_path(m)
    if path.exists():
        import gzip

        if records != json.loads(gzip.decompress(path.read_bytes())):
            raise ValueError("Existing public results differ")
    else:
        with path.open("xb") as f:
            f.write(seal.packed(records))
    print(m, "aggregate counts recomputed", len(records))


def main():
    seal.check()
    exam = json.loads((d.ROOT / "exam.json").read_bytes())
    expected = json.loads(sources.META.read_bytes())["hashes"]["exam"]
    if sources.tasks.hashed(exam) != expected:
        raise ValueError("Changed answer key")
    y = np.asarray(exam, dtype="uint8")
    if y.shape != (d.FAMILIES, d.TEST) or not np.all(y.sum(1) == d.TEST // 2):
        raise ValueError("Unexpected key")
    for m in d.MODELS:
        grade(m, y)


if __name__ == "__main__":
    main()
