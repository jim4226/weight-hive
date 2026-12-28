"""Pre-register, capture and score previously excluded single-vote comments."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from articles import study as text
from direct.run import Machine, atomic_npz
from handoff import engine, examples
from handoff import study as first
from metastep import online
from metastep import study as meta
from perspective import capture, model, refit_study
from perspective import refit_fit as fit
from scope.study import write_new

from . import outcome, source

ROOT = examples.ROOT
CACHE = Path("cache/single")
LOCK = ROOT / "results/single/lock.json"
DEST = Path("runs/single/summary.json")
SEED = 90711
GROUPS = 20


def plan():
    cfg = json.loads(meta.PUBLIC.read_bytes())
    if cfg["inputs"] != meta.plan():
        raise ValueError("Changed fitted updater")
    return dict(
        files={
            k: sha256((ROOT / "single" / k).read_bytes()).hexdigest()
            for k in ("source.py", "outcome.py", "study.py", "design.md")
        },
        capture=capture.recipe(),
        handoff=cfg["inputs"]["session"],
        update=sha256(meta.PUBLIC.read_bytes()).hexdigest(),
        earlier=sha256(meta.PUBLIC.with_name("summary.json").read_bytes()).hexdigest(),
        new=4952,
        old=50369,
        readers=62,
        groups=GROUPS,
        permutation=SEED,
        draws=outcome.DRAWS,
        bootstrap=outcome.SEED,
        methods=list(outcome.METHODS),
        paired=[list(x) for x in outcome.PAIRS],
    )


def freeze():
    if (CACHE / "single").exists() or DEST.exists():
        raise FileExistsError("Already started")
    examples = source.select()
    first.write(CACHE / "lock.json", dict(inputs=plan(), data=source.d.fingerprint(examples)))


def verify():
    raw = LOCK.read_bytes()
    cfg = json.loads(raw)
    if cfg["inputs"] != plan():
        raise ValueError("Code changed")
    examples = source.select()
    if source.d.fingerprint(examples) != cfg["data"]:
        raise ValueError("Wrong sample")
    return raw, examples


def encode(args):
    header, comments = verify()
    rt = Machine(args.assets, args.device, text.pacer(args))
    with rt.torch.inference_mode():
        for start, ids in capture.chunks(comments):
            path, record = capture.shard(CACHE, "single", start)
            take = [comments[i] for i in ids]
            meta = capture.identity("single", start, take, args.device, str(rt.torch.__version__))
            if not path.exists() and not record.exists():
                values = capture.encode(rt, [row.text for row in take])
                atomic_npz(path, **values)
                write_new(record, dict(**meta, features=fit.digest(path)))
            capture.inspect(path, record, meta)
            print(start + len(ids), "/", len(comments), "captured", flush=True)
    if not rt.restored() or header != LOCK.read_bytes():
        raise RuntimeError("Provenance changed")


def orders(ids):
    rng = np.random.default_rng(SEED)
    grouping = np.array_split(rng.permutation(np.unique(ids)), GROUPS)
    for group in grouping:
        rows = []
        for key in group:
            ordered = rng.permutation(np.flatnonzero(ids == key))
            for i in range(0, len(ordered), engine.LENGTH):
                part = ordered[i : i + engine.LENGTH]
                rows.append(np.pad(part, (0, engine.LENGTH - len(part)), constant_values=-1))
        yield np.stack(rows)


def read(comments):
    orig, params, _ = fit.original(())
    state = refit_study.verify(json.loads((examples.PRIOR / "lock.json").read_bytes()), 67, 28)
    raw, sig = capture.read(CACHE, "single", comments)
    x, z = model.Encoding.restore(params).features(raw)
    shared = model.classify(np.column_stack([x, z]) / np.sqrt(2), params["refit"])
    idx, labels = np.asarray([c.votes[0] for c in comments], dtype=int).T
    if orig["dimensions"] != dict(classes=28, readers=67):
        raise ValueError("Changed head")
    sample = examples.Examples(shared, idx, labels, state["bias"], state["bank"])
    with np.load(meta.PRIVATE, allow_pickle=False) as f:
        m = {k: f[k] for k in online.TYPES}
    if meta.identity(m) != json.loads(meta.PUBLIC.read_bytes())["matrices"]:
        raise ValueError("Wrong learned weights")
    return sig, sample, m


def play(order, sample, rules, cfg, period):
    first = engine.score_one(order, sample, cfg, period)
    second = online.measure(order, sample, rules, period)
    out = dict(n=second["n"], sessions=len(order))
    for name in outcome.METHODS:
        if name in engine.METHODS:
            sums = [
                [sum(r[tag][name][j] for r in first["stages"].values()) for j in (0, 1, 4)]
                for tag in ("right", "wrong")
            ]
            out[name] = sums
            if name in ("guard", "fresh"):
                for x, y in zip(sums, second[name + "_fixed"], strict=True):
                    if abs(x[0] - y[0]) > 1.0e-6 or x[1:] != y[1:]:
                        raise ValueError("Two implementations differ")
        else:
            out[name] = second[name]
    return out


def score():
    if DEST.exists():
        raise FileExistsError(DEST)
    header, comments = verify()
    sig, sample, rules = read(comments)
    cfg = json.loads(first.LOCK.read_bytes())["selection"]
    data = {k: [] for k in engine.FEEDBACK}
    for i, order in enumerate(orders(sample.readers)):
        for k, period in engine.FEEDBACK.items():
            data[k].append(play(order, sample, rules, cfg, period))
        print(i + 1, "/", GROUPS, flush=True)
    totals = {k: outcome.report(rows) for k, rows in data.items()}
    if header != LOCK.read_bytes() or plan() != json.loads(header)["inputs"]:
        raise RuntimeError("Record changed")
    first.write(
        DEST, dict(lock=sha256(header).hexdigest(), features=sig, groups=data, summary=totals)
    )
    print(totals["every"]["effects"]["guard_dense_over_static"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "encode", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cli.add_argument("--pause", type=float, default=0)
    cli.add_argument("--thermal", action="store_true")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "encode":
        encode(args)
    else:
        score()
