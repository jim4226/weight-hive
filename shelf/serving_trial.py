"""Repeat placement and routing live, before opening the archived answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from articles import adapt, features, study as old
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from . import engine, place, service, source, study

FILES = ("shelf/serving_trial.py", "shelf/service.py", "shelf/service.md")
ARCHIVE = study.PUBLIC.parent / "summary.json"
DEST = Path("runs/shelf/service.json")


@torch.inference_mode()
def one(rt, vocab, group, seed):
    """No evaluation decision, identity or answer from the archive enters this function."""
    support, queries, _ = engine.split(group, np.random.default_rng(seed))
    tmp, profiles = engine.learn(rt, vocab, support[:, :1])
    cutoff = study.RULES["weights"]["thresholds"]["activation"]
    sim = engine.inspect_prefix(rt, support[:, 1, :32].copy(), profiles)[0]
    losses = engine.table(rt, vocab, support[:, 1].copy(), tmp)[:, :, 0] / 96
    mask = place.validation(losses, sim, cutoff)["chosen"]
    update, profiles = engine.learn(rt, vocab, support)
    del tmp
    actual = []
    with service.installed(rt, update, profiles, mask, engine.STEP, cutoff) as deployed:
        for i in range(12):
            choice = deployed.open(queries[i : i + 1, :32].copy())
            actual.append(choice.finish(vocab, queries[i : i + 1, 32:].copy()))
            if i % 4 == 3:
                rt.pace()
    if not rt.restored():
        raise ValueError("Model restoration failed")
    # Only now run the original control on unchanged weights. Capture the
    # per-token values in memory for a stronger test than matching totals.
    sims = engine.inspect_prefix(rt, queries[:, :32].copy(), profiles)[0]
    bits = place.routes(sims, cutoff)
    ids, r, z = engine._take(rt, queries)
    effects = update.proposals(z[:, 31:127])
    raw = r[:, 31:127].clone()
    for i, m in enumerate(place.effective(mask, bits)):
        keys = [j for j, bit in enumerate(place.BITS) if bit & int(m)]
        if keys:
            raw[i] += engine.STEP * effects[i, keys].sum(dim=0)
    loss, top = adapt.measures(raw, vocab.indices(ids[:, 32:]), vocab)
    measured = np.stack([item["loss"] for item in actual])
    largest = float(np.max(np.abs(measured - loss.cpu().numpy())))
    cosine = float(np.max(np.abs(sims - np.stack([item["cosine"] for item in actual]))))
    changed = int(np.sum(np.stack([item["top"] for item in actual]) != top.cpu().numpy()))
    route = [item["route"] for item in actual]
    rt.pace()
    return dict(
        mask=mask,
        routes=route,
        calls=sum(int(item["call"]) for item in actual),
        correct=sum(item["correct"] for item in actual),
        nll_sum=float(measured.sum()),
        route_disagreements=int(np.sum(bits != route)),
        winner_disagreements=changed,
        max_cosine_error=cosine,
        max_loss_error=largest,
        restored=bool(rt.restored()),
    )


def run(args):
    plan = json.loads(study.PUBLIC.read_bytes())
    if plan != study.fingerprint():
        raise ValueError("Unexpected shelf protocol")
    if DEST.exists():
        raise FileExistsError(DEST)
    code = {f: digest(study.ROOT / f) for f in FILES}
    rt = Machine(args.assets, args.device, old.pacer(args))
    vocab = features.Vocabulary(rt)
    groups, count = source.select(rt.tokenizer)
    if len(groups) != 33 or count != 201:
        raise ValueError("Unexpected manual count")
    records = []
    start = perf_counter()
    for i, g in enumerate(groups):
        records.append(one(rt, vocab, g, study.ORDER + i))
        print(f"Live group {i + 1} / 33  {perf_counter() - start:.1f}s", flush=True)
    if not rt.restored() or code != {f: digest(study.ROOT / f) for f in FILES}:
        raise RuntimeError("Projection or implementation changed")
    data = dict(
        files=code,
        lock=digest(study.PUBLIC),
        archive=digest(ARCHIVE),
        torch=str(torch.__version__),
        device=args.device,
        rows=records,
    )
    DEST.parent.mkdir(exist_ok=True, parents=True)
    write_new(DEST, data)
    print(DEST, digest(DEST))
    result = json.loads(ARCHIVE.read_bytes())
    for key in ("calls", "correct", "winner_disagreements", "route_disagreements"):
        print(key, sum(x[key] for x in records))
    print(
        "Placement differences",
        sum(
            a["mask"] != b["validation"]["plan"]["chosen"]
            for a, b in zip(records, result["rows"], strict=True)
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--thermal", action="store_true")
    run(cli.parse_args())
