"""Evaluate a sealed cache with paired streams. No raw text or activations in the output."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .compare import (ACTIVE, METHODS, SIGNALS, WIDTH, Replay, baselines, choose_labels,
                      fit, oracle_only, paired_summary, predict)
from .fastweights import Decoder, merged_check
from .intent_data import (CLINC_FILES, INTENTS, PROMPT_REV, REVISION, ROTATIONS, SEEDS,
                          TOOLS, digest, examples, normalized)

CHECKPOINTS = (96, 384)


def csv_out(p, records):
    with p.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def open_cache(root: Path, cache: Path):
    log = json.loads((cache/"run.json").read_text(encoding="utf-8"))
    if (log["model_revision"] != REVISION or log["data_sha256"] != CLINC_FILES["data/data_full.json"]
            or log["prompt_revision"] != PROMPT_REV or log["rotations"] != list(ROTATIONS)):
        raise ValueError("the cache and protocol differ")
    for name in ("model.npz", "train.npz", "test.npz"):
        if digest(cache/name) != log["file_hashes"][name]:
            raise ValueError(f"the cached file changed: {name}")
    with np.load(cache/"model.npz", allow_pickle=False) as m:
        gamma = m["gamma"]
        model = Decoder(m["answer"] * gamma[None, :], float(m["eps"]))
        weight = m["weight"]
    tr, label_tr = examples(root, "train")
    te, label_te = examples(root, "test")
    train = Replay.load(cache/"train.npz", tr)
    test = Replay.load(cache/"test.npz", te)
    for sample in (train, test):
        decoded = model.logits(sample.data.residual)
        if not np.allclose(sample.views[0], decoded, rtol=1e-4, atol=2e-4):
            raise ValueError("cached decoder does not match the original model")
        if np.any(sample.views[0].argmax(1) != decoded.argmax(1)):
            raise ValueError("reconstructed answers differ")
    return model, gamma, weight, train, np.asarray(label_tr), test, np.asarray(label_te), log


def support_indices(seed, total, n):
    return np.random.default_rng(seed).permutation(total)[:n]


def evaluate(root: Path, cache: Path, dest: Path):
    if dest.exists():
        raise FileExistsError("Provide a fresh directory for results")
    model, gamma, w, train, labels, test, truth, log = open_cache(root, cache)
    primary = truth < ACTIVE
    controls = ~primary
    test_text = [normalized(q) for q in test.texts]
    counts = {}
    metrics = []
    intent_rows = []
    evidence_rows = []
    predictions = []
    checks = []
    for n in CHECKPOINTS:
        for budget in SIGNALS:
            correct = {key: [] for key in METHODS}
            for seed in SEEDS:
                ids = support_indices(seed, len(labels), n)
                stream = train.select(ids)
                tr, y, kept = choose_labels(stream, budget, None if budget=="self" else labels[ids])
                bank = fit(model, tr.data, y)
                guesses = predict(model, bank, test)
                guesses.update(baselines(tr, y, test, gamma))
                # The only prediction function allowed to see a true test label.
                guesses["oracle"] = oracle_only(model, bank, test, truth)
                if set(guesses) != set(METHODS):
                    raise ValueError("unexpected comparison set")
                known = {normalized(q) for q in stream.texts}
                unique = np.array([q not in known for q in test_text])
                route = guesses["base"] // WIDTH
                active = np.asarray([i < len(TOOLS) and TOOLS[i] in bank.tools for i in route])
                before = guesses["base"] == truth
                after = guesses["hive"] == truth
                evidence_rows.append(dict(
                    support=n, signal=budget, seed=seed, retained=len(y),
                    retained_correct=int(np.sum(y == labels[ids][kept])),
                    tools=len(bank.tools), bytes=sum(d.size for d in bank.tools.values()),
                    shared_bytes=bank.shared.size, shared_rank4_bytes=bank.compact.size,
                    calls=int(np.sum(primary & active)), matched_route=int(np.sum(primary & (route == truth//WIDTH))),
                    changed=int(np.sum(primary & (guesses["base"]!=guesses["hive"]))),
                    fixed=int(np.sum(primary & ~before & after)), broke=int(np.sum(primary & before & ~after)),
                    control_calls=int(np.sum(controls & active)), duplicates=int(np.sum(primary & ~unique))))
                if n == CHECKPOINTS[-1] and seed == SEEDS[0]:
                    for j, (name, tool) in enumerate(bank.tools.items()):
                        rows = np.arange(j, len(truth), len(TOOLS))[:16]
                        check = merged_check(model, test.data.select(rows), w, tool)
                        if check["choice_disagreements"] or check["max_logit_difference"] > 0.001:
                            raise ValueError(f"merge check failed: {check}")
                        checks.append({"signal": budget, "tool": name, **check})
                for method in METHODS:
                    good = guesses[method] == truth
                    correct[method].append(good)
                    metrics.append(dict(support=n, signal=budget, seed=seed, method=method,
                                        correct=int(good[primary].sum()), total=int(primary.sum()),
                                        control_correct=int(good[controls].sum()), control_total=int(controls.sum()),
                                        unique_correct=int(np.sum(good & primary & unique)),
                                        unique_total=int(np.sum(primary & unique))))
                    for i, name in enumerate(INTENTS):
                        rows = truth==i
                        intent_rows.append(dict(support=n, signal=budget, seed=seed, method=method,
                                                intent=name, correct=int(good[rows].sum()), total=int(rows.sum())))
                # Use official filtered row order as a stable ID. No utterances are written.
                for i in range(len(truth)):
                    predictions.append(dict(support=n, signal=budget, seed=seed, row=i, target=int(truth[i]),
                                            seen=int(not unique[i]), **{m:int(guesses[m][i]) for m in METHODS}))
            summary = paired_summary({k:np.stack(v) for k,v in correct.items()}, truth)
            counts[f"{n}_{budget}"] = summary
            line = " ".join(f"{m}={summary['accuracy'][m]*100:.2f}" for m in METHODS)
            print(f"{n} {budget} {line} threshold={summary['win']}", flush=True)
    dest.mkdir(parents=True)
    csv_out(dest/"scores.csv", metrics)
    csv_out(dest/"intents.csv", intent_rows)
    csv_out(dest/"edits.csv", evidence_rows)
    csv_out(dest/"predictions.csv", predictions)
    report = dict(summary=counts, transport_checks=checks, extraction=log)
    (dest/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    evaluate(options.assets, options.cache, options.out)
