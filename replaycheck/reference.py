"""CPU-only reference policies. Generate and seal predictions before grading."""

import argparse
from hashlib import sha256
import gzip
from pathlib import Path
import time

import numpy as np

from direct.run import atomic_npz
from prospect import edit
from . import capture, design as d, lock, play, seal, sources, tally

NAMES = ("frozen", "private", "share", "count_original", "count_exposed")
COLUMNS = ("log", "gain", "packed")
LOCAL = Path("runs/replaycheck")
PROOF = "reference-commitment.json"


class Count:
    """Direct count maximization. Break ties keep, then share, then fork."""

    @staticmethod
    def choose(parent, scores):
        return int(np.argmax(scores))


def stamp(model):
    return d.hashcode(
        lock.verify(), model, d.digest(__file__), d.digest("replaycheck/play.py"),
        d.digest("replaycheck/BASELINES.md"), d.digest("replaycheck/tally.py"),
    )


def destination(model):
    return d.ROOT / model / "reference.npz"


def data(model):
    dev, cap = tally.inputs(model)
    tests = []
    for i in range(d.FAMILIES):
        where, code = capture.where(model, i)
        with np.load(where, allow_pickle=False) as src:
            if str(src["recipe"]) != code:
                raise ValueError("Wrong upstream features")
            fields = {name: src[name][:, 48:] for name in ("r", "z")}
            tests.append(edit.convert(dict(fields, d=src["d"], eps=src["eps"])))
    y = np.asarray(sources.source("practice"), dtype=np.uint8)
    if y.shape != (d.FAMILIES, 48):
        raise ValueError("Expected practice answers only")
    return dev, y, tests, cap


def count_policy(arm, fold, seed, order, j, x, y, limit):
    steps = play.run(arm, fold, seed, order, j, x, y, Count(), limit, (0, 1))
    rows = [r.row[:10] for r in steps]
    saved = {k: r.candidate for k, r in zip(order, steps, strict=True) if r.row[1] == d.FORK}
    last = steps[-1]
    parent = last.candidate if last.row[1] == d.SHARE else last.before
    return rows, parent, saved


def all_share(order, j, x, y, limit):
    parent = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
    for k in order:
        parent = edit.propose(x[k].part(slice(16)), y[k][:16], parent, j, limit)
    return parent


def one_specialist(i, j, x, y, zero, limit):
    trial = edit.propose(x.part(slice(16)), y[:16], zero, j, limit)
    held = x.part(slice(16, 48))
    gain = sum(held.response(trial, j) == y[16:]) - sum(held.response(zero, j) == y[16:])
    return trial, int(gain)


def prepare(model):
    before = time.monotonic()
    dev, labels, tests, limit = data(model)
    zero = np.zeros(dev[0].x.shape[-1], dtype=np.float64)
    histories, scores, answers, isolated = [], [], [], {}
    for h, (fold, seed, j, panel, order) in enumerate(d.runs()):
        x = {i: dev[i] for i in order}
        y = {i: labels[i] for i in order}
        # A private fit depends on only its key, label mapping and the fixed parent.
        for i in order:
            if (i, j) not in isolated:
                isolated[i, j] = one_specialist(i, j, x[i], y[i], zero, limit)
        saved = {i: isolated[i, j][0] for i in order}
        scores.append([isolated[i, j][1] for i in order])
        controls = [count_policy(a, fold, seed, order, j, x, y, limit) for a in d.ARMS[:2]]
        histories.append([r[0] for r in controls])
        strategies = [(zero, {}), (zero, saved), (all_share(order, j, x, y, limit), {})]
        strategies.extend((parent, bank) for _, parent, bank in controls)
        if any(set(bank).intersection(panel) for _, bank in strategies):
            raise ValueError("Panel received a specialist")
        # No test questions or grade labels reach the policy functions above.
        record = np.empty((len(strategies), 2, d.FAMILIES, d.TEST // 8), dtype=np.uint8)
        for i, view in enumerate(tests):
            for a, (parent, bank) in enumerate(strategies):
                w = bank.get(i, parent)
                for mapping in (0, 1):
                    record[a, mapping, i] = np.packbits(view.response(w, mapping))
        answers.append(record)
        if (h + 1) % 50 == 0:
            print(model, h + 1, "elapsed", round(time.monotonic() - before, 2), flush=True)
    return dict(log=np.asarray(histories, dtype=np.uint8), gain=np.asarray(scores, dtype=np.int8),
                packed=np.asarray(answers, dtype=np.uint8), stamp=stamp(model))


def read(model):
    n = len(list(d.runs()))
    with np.load(destination(model), allow_pickle=False) as f:
        if str(f["stamp"]) != stamp(model):
            raise ValueError("Stale reference predictions")
        bank = {key: f[key] for key in COLUMNS}
    for k, shape, kind in (
        ("log", (n, 2, d.N, 10), "uint8"), ("gain", (n, d.N), "int8"),
        ("packed", (n, len(NAMES), 2, d.FAMILIES, d.TEST // 8), "uint8"),
    ):
        if bank[k].shape != shape or bank[k].dtype != kind:
            raise ValueError("Invalid reference archive")
    return bank


def decision_path(model, root):
    return root / (model + "-reference-decisions.json.gz")


def save_or_compare(where, payload, write):
    if write and not where.exists():
        with where.open("xb") as f:
            f.write(payload)
    raw = where.read_bytes()
    if where.suffix == ".gz":
        raw, payload = gzip.decompress(raw), gzip.decompress(payload)
    if raw != payload:
        raise ValueError("Secondary record mismatch " + str(where))


def register(root, write=False):
    root.mkdir(parents=True, exist_ok=True)
    proof = {}
    for m in d.MODELS:
        r = read(m)
        logs = []
        for h, (_, _, _, panel, _) in enumerate(d.runs()):
            pred = r["packed"][h]
            if not np.array_equal(pred[0][:, panel], pred[1][:, panel]):
                raise ValueError("Frozen and specialist panels disagree")
            logs.append(dict(log=r["log"][h].tolist(), gain=r["gain"][h].tolist(),
                             digest=sha256(pred.tobytes()).hexdigest()))
        proof[m] = dict(digest=sha256(d.data(logs)).hexdigest(), stamp=stamp(m))
        save_or_compare(decision_path(m, root), seal.packed(logs), write)
    save_or_compare(root / PROOF, d.data(dict(models=proof, methods=NAMES)), write)
    print("Reference prediction commitment", d.digest(root / PROOF))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=(*d.MODELS, "seal"))
    p.add_argument("--root", type=Path, default=LOCAL)
    args = p.parse_args()
    if args.mode == "seal":
        register(args.root, True)
    else:
        path = destination(args.mode)
        if not path.exists():
            atomic_npz(path, **prepare(args.mode))
        print(args.mode, read(args.mode)["packed"].shape)
