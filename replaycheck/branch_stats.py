"""Score and summarize the exploratory save-on-veto study with the original labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import branch_audit as audit, design as d, stats


def score(root):
    from . import branching as b, grade, seal
    from paper.journal import verify_from_predictions as alternate

    audit.check(root, ungraded=True)
    logs = audit.read(root, "fallback-decisions.json.gz")
    stamp = b.fingerprint()
    raw = d.ROOT / "exam.json"
    if d.digest(raw) != audit.read(root, "tasks.json")["hashes"]["exam"]:
        raise ValueError("Changed grading key")
    y = np.asarray(json.loads(raw.read_bytes()), dtype=np.uint8)
    if y.shape != (37, 48) or not np.all(y.sum(axis=1) == 24):
        raise ValueError("Malformed key")
    packed = np.packbits(y, axis=1)
    totals = []
    for h, (_, _, j, panel, order) in enumerate(d.runs()):
        rows, answers = b.load(h, stamp)
        if logs[h] != b.entry(rows, answers):
            raise ValueError("Ungraded archive has changed")
        block = []
        for row, answer in zip(rows, answers, strict=True):
            marks = grade.measure(answer, row, panel, order, j, y)
            counts = alternate.compare(answer, packed)
            alternate.check_steps(counts, row, list(panel), order, j, marks)
            block.append(marks)
        totals.append(block)
    b.save(root / "fallback-counts.json.gz", seal.packed(totals))


def summary(root):
    means, paths = audit.check(root)
    seen = np.array(paths, dtype=np.int64)
    w = stats.weights()
    rng = np.random.default_rng(722901)
    samples = rng.integers(0, 4, (10000, 37, 4))
    effects = {}
    for a, b in [(1, 0), (2, 0), (3, 2), (3, 1), (3, 0)]:
        delta = seen[:, a] - seen[:, b]
        result = stats.interval(delta * (100 / 1440), w)
        # Verify by explicit integer reindexing, pairing the two mappings.
        diffs = delta.reshape(37, 4, 2).sum(2)
        boot = diffs[np.arange(37)[None, :, None], samples].sum((1, 2))
        scale = 100 / (1440 * 296)
        exact = np.array([delta.sum(), *np.percentile(boot, (2.5, 97.5))]) * scale
        if not np.allclose(exact, result, atol=1e-10, rtol=0.):
            raise ArithmeticError("Inconsistent intervals")
        effects[audit.NAMES[a] + "-" + audit.NAMES[b]] = result
    return dict(means=means, final=stats.round6(effects), seed=722901, draws=10000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    p.add_argument("--score", action="store_true", help="Requires committed local predictions")
    args = p.parse_args()
    if args.score:
        score(args.root)
    data = summary(args.root)
    out = args.root/"fallback.json"
    if args.score and not out.exists():
        with out.open("xb") as f:
            f.write(d.data(data))
    if d.data(data) != out.read_bytes():
        raise ValueError("Exploratory summary differs")
    print(json.dumps(data))


if __name__ == "__main__":
    main()
