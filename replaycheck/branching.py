"""Four exploratory histories. No final labels or score records are inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from direct.run import atomic_npz
from prospect import decide, edit, stream
from . import capture, design as d, play, predict, seal, sources

MODEL = "large"
ARMS = ("sample_keep", "sample_save", "full_keep", "full_save")
CACHE = d.ROOT / "fallback"
DEFAULT = Path("runs/replaycheck")


def rule(vote, new_delta, old_delta, save):
    if vote == d.KEEP or new_delta <= 0:
        return d.KEEP
    if vote == d.SHARE and old_delta < 0:
        return d.FORK if save else d.KEEP
    return vote


def full_counts(x, y, earlier, protected, j, parent, candidate):
    """Use the old audit blocks only. Private vectors have identical answers."""
    total = [0, 0]
    for k in earlier:
        if k in protected:
            continue
        view = x[k].part(slice(32, 48))
        for a, w in enumerate((parent, candidate)):
            total[a] += int(np.count_nonzero(view.response(w, j) == y[k][32:48]))
    return total


def history(arm, spec, x, y, voter, limit):
    fold, seed, j, _, order = spec
    full, save = divmod(ARMS.index(arm), 2)
    if set(order) != set(x) or set(x) != set(y):
        raise ValueError("Panel reached an update")
    if any(v.x.shape[:2] != (2, 48) or y[k].shape != (48,) for k, v in x.items()):
        raise ValueError("Expected practice data")
    parent = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
    protected, path = {}, []
    for t, (k, ranks) in enumerate(zip(order, play.banks(fold, seed), strict=True)):
        v = edit.propose(x[k].part(slice(0, 16)), y[k][:16], parent, j, limit)
        pairs = ranks[:16]
        probe = stream.check(k, 16, x, y, parent, v, protected, pairs, j)
        vote = voter.choose(parent, probe.scores())
        sample = stream.check(k, 32, x, y, parent, v, protected, pairs, j)
        current = sample.new_edit - sample.new_parent
        delta = sample.past_edit - sample.past_parent
        totals = [-1, -1]
        if vote == d.SHARE and current > 0:
            totals = full_counts(x, y, order[:t], protected, j, parent, v)
            if full:
                delta = totals[1] - totals[0]
        action = rule(vote, current, delta, save)
        row = [vote, action, *vars(probe).values(), *vars(sample).values(), *totals]
        path.append(play.Record(parent, v, list(map(int, row))))
        if action == d.SHARE:
            parent = v
        elif action == d.FORK:
            protected[k] = v
    return path


def fingerprint():
    return d.hashcode(
        "save-after-veto-1", predict.fingerprint(MODEL),
        d.digest(__file__), d.digest("replaycheck/FALLBACK.md"),
    )


def location(h):
    return CACHE / f"branch-{h:03d}.npz"


def load(h, stamp):
    with np.load(location(h), allow_pickle=False) as r:
        if str(r["version"]) != d.hashcode(stamp, h):
            raise ValueError("Stale exploratory history")
        rows, answers = r["rows"], r["answers"]
    if (rows.shape != (4, 30, 12) or rows.dtype != np.int16
            or answers.shape != (4, 2, 30, 2, 37, 6) or answers.dtype != np.uint8):
        raise ValueError("Incomplete history")
    return rows, answers


def entry(rows, answers):
    return dict(rows=rows.tolist(), digest=sha256(answers.tobytes()).hexdigest())


def run(assets):
    stamp = fingerprint()
    original = predict.fingerprint(MODEL)
    machine = capture.load_machine(MODEL, assets)
    voter = decide.Voter(machine)
    practice, queries = predict.bank(MODEL, machine)
    y = np.asarray(sources.source("practice"), dtype="uint8")
    limit = 0.02 * float(machine.weight.double().norm()) / np.linalg.norm(voter.axis)
    start = time.monotonic()
    with machine.torch.inference_mode():
        for i, spec in enumerate(d.runs()):
            if not location(i).exists():
                xc, yc = [{k: z[k] for k in spec[-1]} for z in (practice, y)]
                histories = [history(a, spec, xc, yc, voter, float(limit)) for a in ARMS]
                rows = np.asarray([[r.row for r in p] for p in histories], dtype=np.int16)
                answers = np.stack([predict.predict(p, queries) for p in histories])
                machine.restored()
                atomic_npz(location(i), rows=rows, answers=answers, version=d.hashcode(stamp, i))
            rows, answers = load(i, stamp)
            base = predict.load(MODEL, i, original)
            if (not np.array_equal(rows[0, :, :10], base["rows"][0])
                    or not np.array_equal(answers[0], base["answers"][0])):
                raise ValueError("Did not reproduce the original arm")
            if i % 8 == 0 or i == 295:
                print(i+1, "elapsed", round(time.monotonic()-start, 2), voter.features.cache_info())
    machine.restored()
    print("Peak GPU MB", round(machine.torch.cuda.max_memory_allocated() / 1e6))


def save(path, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(b)
    if path.read_bytes() != b:
        raise ValueError(f"Conflict at {path}")


def register(root):
    stamp = fingerprint()
    entries = [entry(*load(h, stamp)) for h, _ in enumerate(d.runs())]
    proof = dict(
        version=stamp,
        model=MODEL,
        digest=sha256(d.data(entries)).hexdigest(),
        code=d.digest(__file__),
        plan=d.digest("replaycheck/FALLBACK.md"),
        original=json.loads((root/"commitment.json").read_bytes())["models"][MODEL]["digest"],
    )
    save(root/"fallback-decisions.json.gz", seal.packed(entries))
    save(root/"fallback-commitment.json", d.data(proof))
    print("Exploratory decisions verified", proof["digest"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("predict", "seal"))
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    args = p.parse_args()
    if args.command == "predict":
        run(args.assets)
    else:
        register(args.root)
