"""Cross-check a batch replay against Qwen receiving only one new token at a time."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import torch

from articles import features, study as old
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from shelf import engine as shelf, place
from dose import engine as matched
from . import engine, online, outcome, rules, source, study

RECORD = study.PUBLIC.parent / "summary.json"
SHARDS = study.DIR / "stream"
RESULT = study.RESULT.with_name("stream.json")


def reference(rt, vocab, prefix, ids, history, updates, nearest, local, scale):
    head = engine._states(rt, prefix, history, updates, nearest, local, scale)
    cost, _ = engine._losses(vocab, head[:, :-1], vocab.indices(prefix[:, 1:]))
    choices = rules.select(cost, nearest)
    states = engine._states(rt, ids[:, :-1], history, updates, nearest, local, scale)[:, 31:]
    loss, winner = engine._losses(vocab, states, vocab.indices(ids[:, 32:]))
    weights, _, till, last = rules.policy(choices, loss)
    outputs = engine._mixtures(vocab, states, loss, weights)
    for k in ("leave", "write", "call", "preview"):
        idx = choices["fixed"][k]
        outputs[k] = (engine._choose(loss, idx), engine._choose(winner, idx))
    return dict(
        scores={k: outputs[k] for k in online.COLUMNS},
        extra=till,
        done=last,
        gain=choices["gains"],
        best=choices["best"],
        frozen=choices["fixed"]["preview"],
    )


def _count(a, b):
    return int((a != b).sum())


def _validate(rows, teacher, vocab, ids):
    y = vocab.indices(ids[:, 32:])
    for i, row in enumerate(rows):
        cells = matched._record({k: (a[i], b[i]) for k, (a, b) in teacher["scores"].items()}, y[i])
        for k, v in cells.items():
            expected = row["metrics"][k]
            if v[1:] != expected[1:] or abs(v[0] - expected[0]) > 1e-5:
                raise ArithmeticError(f"Original batch score changed in {k}")
        if int(teacher["best"][i]) - 2 != row["best"] or int(teacher["extra"][i]) != row["extra"]:
            raise ArithmeticError("Recorded choices changed")


def compare(reference, observed):
    scores = {}
    for k, (a, b) in reference["scores"].items():
        c, d = observed["scores"][k]
        scores[k] = [int((b != d).sum()), float((a - c).abs().max())]
    return dict(
        scores=scores,
        branches={
            k: _count(reference[k], observed[k]) for k in ("best", "frozen", "extra", "done")
        },
        max_gain_error=float((reference["gain"] - observed["gain"]).abs().max()),
    )


@torch.inference_mode()
def group(rt, vocab, raw, seed, rows):
    support, q, _ = shelf.split(raw, np.random.default_rng(seed))
    upd, profiles = shelf.learn(rt, vocab, support)
    matrix = upd.dense(matched.STEP)
    local, scale = matched.scales(matrix)
    sim = shelf.inspect_prefix(rt, q[:, :32].copy(), profiles)[0]
    nearest = torch.tensor([int(v).bit_length() - 1 for v in place.routes(sim, -1)], device=rt.dev)
    history = torch.as_tensor(support.reshape(4, 256), device=rt.dev)
    ids = torch.as_tensor(q, device=rt.dev)
    # The streaming object does not have a reference to the future array or to
    # the archived observations. The callback is its only observation channel.
    step = online.incremental(
        rt, vocab, ids[:, :32].clone(), history, nearest, matrix, lambda i: ids[:, 32 + i].clone()
    )
    checks = []
    for start in range(0, len(ids), 4):
        cut = slice(start, start + 4)
        t = reference(
            rt, vocab, ids[cut, :32].clone(), ids[cut], history, upd, nearest[cut], local, scale
        )
        _validate(rows[cut], t, vocab, ids[cut])
        obs = {k: v[cut] for k, v in step.items() if k != "scores"}
        obs["scores"] = {k: (a[cut], b[cut]) for k, (a, b) in step["scores"].items()}
        checks.append(compare(t, obs))
        rt.pace()
    if not rt.restored():
        raise RuntimeError("Base model changed")
    return checks


def main(args):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if json.loads(study.PUBLIC.read_bytes()) != study.protocol():
        raise ValueError("Protocol changed")
    paper = json.loads(RECORD.read_bytes())
    if paper["lock"] != digest(study.PUBLIC):
        raise ValueError("Different source run")
    rt = Machine(args.assets, args.device, old.pacer(args))
    vocab = features.Vocabulary(rt)
    groups, counts = source.select(rt.tokenizer, study.BATCH)
    if counts != study.COUNTS:
        raise RuntimeError("Inputs changed")
    meta = dict(
        checkpoint=study.protocol()["model"],
        record=digest(RECORD),
        device=args.device,
        torch=str(torch.__version__),
        code={k: digest(study.ROOT / "veto" / k) for k in ("stream.py", "online.py")},
    )
    SHARDS.mkdir(parents=True, exist_ok=True)
    report = {k: [] for k in outcome.DOMAINS}
    for i in range(study.BATCH):
        for j, k in enumerate(outcome.DOMAINS):
            path = SHARDS / f"{k}-{i:02}.json"
            key = dict(**meta, domain=k, index=i, seed=study.ORDER + i + j * 1000)
            if not path.exists():
                record = group(rt, vocab, groups[k][i], key["seed"], paper["groups"][k][i])
                tmp = path.with_suffix(".part")
                write_new(tmp, dict(**key, stats=record))
                tmp.rename(path)
            sample = json.loads(path.read_bytes())
            if any(sample[t] != v for t, v in key.items()):
                raise ValueError("Incompatible run")
            report[k].append(sample["stats"])
            print(f"{i * 2 + j + 1} / {study.BATCH * 2} groups", flush=True)
    if not rt.restored() or digest(RECORD) != meta["record"]:
        raise RuntimeError("Changed dependency")
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    write_new(RESULT, dict(**meta, restored=True, rows=report))
    print(RESULT, digest(RESULT))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--thermal", action="store_true")
    main(cli.parse_args())
