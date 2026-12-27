"""Test incremental output heads against the stored-history implementation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import ACTIVE, paired_summary
from .evaluate import csv_out, support_indices
from .heads import Heads
from .holdout import read
from .intent_data import SEEDS, examples, normalized
from .online import BLOCK, Learner, Parent
from .online_data import LABELS, read_cache
from .online_eval import STREAM_SIZE

MODES = ("frozen", "trust", "confirmed", "shuffled", "labels")
CHECKS = (96,384)


def update(heads, vectors, y, mode):
    """Only the labeled upper-information reference can substitute target IDs."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    out = heads.begin(vectors)
    if mode == "frozen":
        heads.discard()
    elif mode == "labels":
        heads.discard()
        heads._write(vectors, y)
    elif mode == "trust":
        heads.finish(np.ones(out.shape, dtype=bool))
    else:
        bits = out == y
        heads.finish(np.roll(bits,13) if mode=="shuffled" else bits)
    return out


def compare(arrays, truth, other):
    s = paired_summary({"hive": arrays["confirmed"], "frozen": arrays["frozen"],
                        other: arrays[other]}, truth, comparisons=(other,), caller="frozen")
    s["control_change_vs_frozen"] = s.pop("control_difference")
    return {k:v for k,v in s.items() if k not in ("accuracy","control_accuracy","best")}


def run(root, cache, holdout, out):
    if out.exists():
        raise FileExistsError("choose a fresh results directory")
    model, gamma, anchor, train, test, synthetic, _ = read_cache(cache)
    parent = Parent.create(model, gamma, anchor)
    query, info = read(holdout)
    train_text, train_y = examples(root, "train", LABELS)
    texts, val_y = examples(root, "val", LABELS)
    y, truth = np.array(train_y), np.array(val_y)
    vs = parent.embed(query)
    old = parent.embed(test)
    active = truth < ACTIVE
    synthetic_words = {normalized(q) for q in synthetic}
    matches = np.array([normalized(t) in synthetic_words for t in texts])
    metrics, choices, checks = [], [], []
    all_hits = {n:{} for n in CHECKS}
    fixed = Heads(parent).predict(vs)
    for seed in SEEDS:
        ids = support_indices(seed, len(train_text), STREAM_SIZE)
        proto = Learner(parent,"centroid")
        mlp = Learner(parent,"hive")
        models = {k:Heads(parent) for k in MODES}
        initial = models["confirmed"].scores(vs)
        missed = 0
        for stop in range(BLOCK,STREAM_SIZE+1,BLOCK):
            block = ids[stop-BLOCK:stop]
            batch = train.select(block)
            vec = parent.embed(batch)
            gold = y[block]
            reference = proto.begin(batch).answer
            proto.finish(reference==gold)
            mlp.finish(mlp.begin(batch).answer==gold)
            for mode, state in models.items():
                issued = update(state, vec, gold, mode)
                if mode=="confirmed":
                    missed += int((issued!=reference).sum())
            if stop not in CHECKS:
                continue
            support_words = {normalized(train_text[i]) for i in ids[:stop]}
            seen = np.array([normalized(q) in support_words for q in texts])
            unique = active & ~(seen | matches)
            answers = {k:bank.predict(vs) for k,bank in models.items()}
            answers["mlp"] = mlp.predict(query).answer
            checks.append(dict(seed=seed, support=stop, training_disagreements=missed,
                               prior_test_disagreements=int(np.sum(
                                   models["confirmed"].predict(old)!=proto.predict(test).answer)),
                               validation_disagreements=int(np.sum(
                                   answers["confirmed"]!=proto.predict(query).answer)),
                               confirmed=int(sum(t.counts.sum() for t in
                                                 models["confirmed"].tools.values())),
                               state_bytes=models["confirmed"].nbytes,
                               reference_bytes=sum(proto.storage().values())))
            for k, labels in answers.items():
                hit = labels==truth
                all_hits[stop].setdefault(k,[]).append(hit)
                metrics.append(dict(seed=seed, support=stop, method=k,
                                    correct=int(hit[active].sum()), total=int(active.sum()),
                                    control_correct=int(hit[~active].sum()),
                                    control_total=int((~active).sum()),
                                    unique_correct=int(hit[unique].sum()), unique_total=int(unique.sum()),
                                    fixed=int((active & hit & (fixed!=truth)).sum()),
                                    broke=int((active & ~hit & (fixed==truth)).sum())))
            for i, label in enumerate(val_y):
                choices.append(dict(seed=seed, support=stop, row=i, target=label, seen=int(seen[i]),
                                    generated=int(matches[i]), **{k:int(v[i]) for k,v in answers.items()}))
        for state in models.values():
            state.reset()
            if not np.array_equal(initial, state.scores(vs)):
                raise RuntimeError("reset changed original scores")
    summary = {}
    for n, data in all_hits.items():
        a = {k:np.stack(v) for k,v in data.items()}
        contrasts = {k:compare(a,truth,k) for k in a if k != "confirmed"}
        summary[n] = dict(accuracy={k:float(v[:,active].mean()) for k,v in a.items()},
                          control_accuracy={k:float(v[:,~active].mean()) for k,v in a.items()},
                          contrasts=contrasts, criterion=all(contrasts[k]["win"] for k in ("frozen","trust")))
        print(n, {k:round(x*100,3) for k,x in summary[n]["accuracy"].items()},
              "criterion",summary[n]["criterion"])
    report = dict(summary=summary, reset_equal=True, run=info,
                  prototype_bytes=parent.prototypes.nbytes, center_bytes=parent.center.nbytes,
                  max_pending_bytes=BLOCK*(parent.center.nbytes+8))
    out.mkdir(parents=True)
    csv_out(out/"scores.csv", metrics)
    csv_out(out/"predictions.csv", choices)
    csv_out(out/"equivalence.csv", checks)
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/online"))
    cli.add_argument("--holdout", type=Path, default=Path("cache/holdout"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.assets, args.cache, args.holdout, args.out)
