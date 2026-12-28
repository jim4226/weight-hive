"""Independent comparison of private prediction arrays with released score counts.

Requires the local feature run's predictions and answer key. This script is for
use after both commitments and grading. It imports none of the adaptation or
grading code and writes no cache or output files. Use --results runs/replaycheck
to check a local replication independent of the released numerical results.
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def ensure(condition, context):
    if not condition:
        raise ValueError(context)


def encoded(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"))+"\n").encode("ascii")


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def forecast_hash(files):
    dig = sha256()
    for tag in ("rows", "shadows", "answers"):
        a = files[tag]
        dig.update(encoded([tag, str(a.dtype), list(a.shape)]))
        dig.update(a.tobytes(order="C"))
    return dig.hexdigest()


def compare(bits, key):
    # The dataset is in canonical answer order, even on reversed prompts.
    # Compare as six packed bytes per task instead of unpacking 48 predictions.
    ensure(bits.shape[-2:] == key.shape and bits.dtype == np.uint8, "answer shape")
    return 48 - np.bitwise_count(bits ^ key).sum(axis=-1, dtype=np.int32)


def schedule(h):
    fold, offset = divmod(h, 8)
    draw, orientation = divmod(offset, 2)
    panel = [(fold+i) % 37 for i in range(7)]

    def priority(i):
        return sha256(encoded(["wh-affected-1", "order", fold, draw, i])).digest()

    return orientation, panel, sorted(set(range(37))-set(panel), key=priority)


def check_steps(correct, rows, panel, order, j, expected):
    # correct has axes (mapping, offer, starting or fitted, key).
    # Track the score currently served to each key instead of storing pointers.
    parent = correct[:, 0, 0].copy()
    active = np.ones(37, dtype=bool)
    earlier = np.zeros(37, dtype=bool)
    served = parent.copy()
    for t, k in enumerate(order):
        old, fitted = correct[:, t].transpose(1, 0, 2)
        ensure(np.array_equal(parent, old), "parent chain broken")
        step = rows[t][1]
        change = fitted[j] - old[j]
        effect = change[active & earlier]
        observed = [
            old[j, k], fitted[j, k], effect.sum(), change[panel].sum(),
            (effect < 0).sum(), (effect > 0).sum(),
        ]
        ensure(observed == expected["tasks"][t][:6], "one-step effect")
        earlier[k] = True
        if step == 1:
            parent = fitted
            served[:, active] = fitted[:, active]
        elif step == 2:
            active[k] = False
            served[:, k] = fitted[:, k]
        else:
            ensure(step == 0, "unrecognized action")
        if t in (9, 19, 29):
            ensure(served[j, panel].tolist() == expected["panel"][(t+1)//10], "panel")
    baseline = correct[:, 0, 0]
    ensure(baseline[j, panel].tolist() == expected["panel"][0], "initial panel")
    for t, k in enumerate(order):
        end = [served[j, k], baseline[j, k], served[1-j, k], baseline[1-j, k]]
        ensure(end == expected["tasks"][t][6:], "final return scores")


def audit(records, cache, key, name):
    def entries(kind):
        return read(records/(name+"-"+kind+".json.gz"))

    def digest(obj):
        return sha256(encoded(obj)).hexdigest()

    primary = read(records/"commitment.json")["models"][name]
    secondary = read(records/"reference-commitment.json")["models"][name]
    decisions, totals = entries("decisions"), entries("counts")
    controls, marks = entries("reference-decisions"), entries("reference-counts")
    ensure(digest(decisions) == primary["digest"], "primary registry")
    ensure(digest(controls) == secondary["digest"], "baseline registry")
    ensure(len(decisions) == len(totals) == len(controls) == len(marks) == 296, "history count")
    with np.load(cache/name/"reference.npz", allow_pickle=False) as r:
        ensure(str(r["stamp"]) == secondary["stamp"], "baseline version")
        packed, assigned, gains = r["packed"], r["log"], r["gain"]
    base = None
    values = packed.size*8
    for h, decision in enumerate(decisions):
        j, panel, order = schedule(h)
        with np.load(cache/name/f"history-{h:03d}.npz", allow_pickle=False) as raw:
            files = {s: raw[s] for s in ("rows", "shadows", "answers")}
        ensure(forecast_hash(files) == decision["sha256"], "ungraded predictions changed")
        ensure(files["rows"].tolist() == decision["rows"], "action log")
        ensure(files["shadows"].tolist() == decision["shadows"], "alternative log")
        answers = files["answers"]
        ensure(answers.shape == (3, 2, 30, 2, 37, 6), "primary prediction size")
        values += answers.size*8
        if base is None:
            base = answers[0, :, 0, 0].copy()
        for arm, correct in enumerate(compare(answers, key)):
            ensure(np.array_equal(base, answers[arm, :, 0, 0]), "initial predictions")
            check_steps(correct, decision["rows"][arm], panel, order, j, totals[h][arm])
        spec = controls[h]
        ensure(spec["digest"] == sha256(packed[h].tobytes()).hexdigest(), "baseline predictions")
        ensure(spec["gain"] == gains[h].tolist() and spec["log"] == assigned[h].tolist(),
               "baseline scores or actions")
        ensure(np.array_equal(base, packed[h, 0]), "nonidentical starting checkpoint")
        ensure(compare(packed[h], key).tolist() == marks[h], "baseline grades")
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", default=Path("results/replaycheck"), type=Path)
    cli.add_argument("--cache", default=Path("cache/replaycheck"), type=Path)
    args = cli.parse_args()
    manifest = read(args.results/"tasks.json")
    path = args.cache/"exam.json"
    ensure(sha256(path.read_bytes()).hexdigest() == manifest["hashes"]["exam"], "grading key")
    y = np.asarray(read(path), dtype=np.uint8)
    ensure(y.shape == (37, 48) and (y <= 1).all() and (y.sum(1) == 24).all(), "held-out answers")
    key = np.packbits(y, axis=1)
    for name in ("large", "qwen", "smol"):
        total = audit(args.results, args.cache, key, name)
        print(name, total, "archived answer bits including repeats checked", flush=True)


if __name__ == "__main__":
    main()
