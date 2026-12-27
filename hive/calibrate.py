"""Second experiment. Calibration, model-written examples, and specialist calls."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .compare import (ACTIVE, SIGNALS, WIDTH, Bank, Replay, baselines, fit, paired_summary, unit)
from .evaluate import csv_out, open_cache, support_indices
from .fastweights import Decoder, dispatch, keep_guesses
from .intent_data import INTENTS, REVISION, SEEDS, TOOLS, digest, examples, normalized


COMPARE = ("raw", "cal1", "cal3", "names", "generated", "prototypes", "caller", "teacher",
           "shared16", "shared4", "shared_route", "nearest", "centroid", "word_nn", "unrestricted")


def standard(scores):
    return ((scores-scores.mean(axis=1, keepdims=True)) /
            np.maximum(scores.std(axis=1, keepdims=True), 1e-6))


def representation(model, gamma, raw):
    return raw * gamma / model.rms(raw)


@dataclass(frozen=True)
class Router:
    """No query batch statistics. Use the same support calibration for every call."""
    center: np.ndarray
    prior: np.ndarray
    names: np.ndarray
    generated: np.ndarray
    prototypes: np.ndarray

    @classmethod
    def from_support(cls, model, gamma, support, names, generated):
        center = representation(model, gamma, support.data.residual).mean(0, keepdims=True)
        prior = support.views.mean(1, keepdims=True)
        name_vecs = unit(representation(model, gamma, names)-center)
        gen_vecs = unit(representation(model, gamma, generated)-center)
        mean_gen = gen_vecs.reshape(len(names), -1, gen_vecs.shape[1]).mean(1)
        return cls(center, prior, name_vecs, unit(mean_gen), unit(name_vecs+mean_gen))

    def scores(self, model, gamma, batch):
        q = unit(representation(model, gamma, batch.data.residual)-self.center)
        cal = batch.views - self.prior
        sem = q @ self.prototypes.T
        return {"raw": batch.views[0], "cal1": cal[0], "cal3": cal.mean(0),
                "names": q @ self.names.T, "generated": q @ self.generated.T,
                "prototypes": sem, "caller": standard(sem)+standard(cal[0]),
                "teacher": standard(sem)+standard(cal.mean(0))}


def train_tools(model, support, answers, mode, feedback=None):
    """In confirmed mode feedback contains one bit per proposal, never a class."""
    if mode == "self" and feedback is None:
        keep = keep_guesses(answers, ACTIVE)
    elif mode == "confirmed" and feedback is not None:
        keep = keep_guesses(answers, ACTIVE, feedback)
    elif mode == "labeled" and feedback is not None:
        answers = feedback
        keep = keep_guesses(answers, ACTIVE)
    else:
        raise ValueError("incorrect feedback budget")
    rows = np.flatnonzero(keep)
    selected = support.select(rows)
    y = answers[rows]
    return fit(model, selected.data, y), selected, y, rows


def restrict(scores, routes):
    columns = np.arange(scores.shape[1])[None, :] // WIDTH
    return np.where(columns == routes[:, None], scores, -np.inf).argmax(1)


def edited_predictions(model: Decoder, bank: Bank, batch: Replay, first):
    route = first // WIDTH
    assigned = np.array([i < len(TOOLS) and TOOLS[i] in bank.tools for i in route])
    local = dispatch(model, bank.tools, TOOLS, batch.data, route)
    other = np.where(route < len(TOOLS), (route+1)%len(TOOLS), route)
    wrong = dispatch(model, bank.tools, TOOLS, batch.data, other)
    wrong_ready = np.array([i < len(TOOLS) and TOOLS[i] in bank.tools for i in other])
    edits = {"hive": np.where(assigned, restrict(local, route), first),
             "unrestricted": np.where(assigned, local.argmax(1), first),
             "wrong": np.where(wrong_ready, restrict(wrong, other), first)}
    for key, delta in (("shared16",bank.shared), ("shared4",bank.compact)):
        joint = model.logits(batch.data.residual + delta(batch.data.z))
        edits[key] = np.where(first < ACTIVE, joint.argmax(1), first)
        if key == "shared16":
            edits["shared_route"] = np.where(first < ACTIVE, restrict(joint,route), first)
    return edits, assigned


def oracle(model, bank, batch, first, truth):
    routes = truth // WIDTH
    active = np.array([i < len(TOOLS) and TOOLS[i] in bank.tools for i in routes])
    local = dispatch(model, bank.tools, TOOLS, batch.data, routes)
    return np.where(active, restrict(local,routes), first)


def additional_cache(root, folder):
    info = json.loads((folder/"generation.json").read_text(encoding="utf-8"))
    if info["model_revision"] != REVISION:
        raise ValueError("mismatched model")
    for f in ("names.npz", "generated.npz", "validation.npz", "synthetic.json"):
        if info["file_hashes"][f] != digest(folder/f):
            raise ValueError("cache changed")
    questions, labels = examples(root, "val")
    val = Replay.load(folder/"validation.npz", questions)
    synth = json.loads((folder/"synthetic.json").read_text(encoding="utf-8"))
    with np.load(folder/"names.npz", allow_pickle=False) as a, np.load(
            folder/"generated.npz",allow_pickle=False) as b:
        names, gen = a["residual"], b["residual"]
    if len(gen)!=len(synth) or len(synth)!=len(INTENTS)*6 or len(names)!=len(INTENTS):
        raise ValueError("unexpected example count")
    return info, val, np.asarray(labels), names, gen, synth


def evaluate(root: Path, cache: Path, extra: Path, dest: Path):
    if dest.exists():
        raise FileExistsError("Provide a fresh result directory")
    model, gamma, _, train, labels, _, _, _ = open_cache(root, cache)
    info, queries, truth, names, gen, synth = additional_cache(root, extra)
    primary = truth < ACTIVE
    ctrl = ~primary
    metrics, edits, predictions, summaries = [], [], [], {}
    synth_keys = {normalized(q) for q in synth}
    control = np.asarray([normalized(q) in synth_keys for q in queries.texts])
    for mode in SIGNALS:
        correct = {}
        for seed in SEEDS:
            ids = support_indices(seed, len(labels), 384)
            support = train.select(ids)
            router = Router.from_support(model, gamma, support, names, gen)
            proposals = router.scores(model, gamma, support)["teacher"].argmax(1)
            feedback = None
            if mode == "confirmed":
                feedback = labels[ids] == proposals
            elif mode == "labeled":
                feedback = labels[ids]
            bank, selected, y, kept = train_tools(model, support, proposals, mode, feedback)
            out = {k:v.argmax(1) for k,v in router.scores(model, gamma, queries).items()}
            first = out["caller"]
            changes, called = edited_predictions(model, bank, queries, first)
            out.update(changes)
            for k, v in baselines(selected, y, queries, gamma).items():
                out[k] = np.where(first < ACTIVE, v, first)
            out["oracle"] = oracle(model, bank, queries, first, truth)
            known = {normalized(q) for q in support.texts}
            matches = np.asarray([normalized(q) in known for q in queries.texts])
            clean = primary & ~matches & ~control
            before = first == truth
            after = out["hive"] == truth
            edits.append(dict(seed=seed, signal=mode, retained=len(y),
                              correct_labels=int((labels[ids][kept]==y).sum()),
                              tools=len(bank.tools), bytes=sum(t.size for t in bank.tools.values()),
                              calls=int((primary & called).sum()),
                              right_topic=int((primary & (first//WIDTH==truth//WIDTH)).sum()),
                              fixed=int((primary & after & ~before).sum()),
                              broke=int((primary & before & ~after).sum()),
                              held_out_calls=int((ctrl & called).sum()),
                              matched_support=int((matches & primary).sum()),
                              matched_synthetic=int((primary & control).sum())))
            for key, a in out.items():
                ok = a == truth
                correct.setdefault(key, []).append(ok)
                metrics.append(dict(seed=seed, signal=mode, method=key, correct=int(ok[primary].sum()),
                                    total=int(primary.sum()), control_correct=int(ok[ctrl].sum()),
                                    control_changed=int((ctrl & (a != first)).sum()),
                                    control_total=int(ctrl.sum()), unique_correct=int(ok[clean].sum()),
                                    unique_total=int(clean.sum())))
            for i in range(len(truth)):
                predictions.append(dict(signal=mode, seed=seed, row=i, target=int(truth[i]),
                                        seen=int(matches[i] or control[i]),
                                        **{key:int(a[i]) for key,a in out.items()}))
        result = paired_summary({k:np.stack(v) for k,v in correct.items()}, truth,
                                comparisons=COMPARE, caller="caller")
        summaries[mode] = result
        print(mode, " ".join(f"{k}={100*v:.2f}" for k,v in result["accuracy"].items()),
              "win",result["win"])
    dest.mkdir(parents=True)
    csv_out(dest/"scores.csv", metrics)
    csv_out(dest/"edits.csv", edits)
    csv_out(dest/"predictions.csv", predictions)
    report = {"summary":summaries, "generation":info,
              "unique_synthetic":len(synth_keys), "validation_matches_to_synthetic":int(control.sum())}
    (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--extra", type=Path, default=Path("cache/followup"))
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    evaluate(opts.assets, opts.cache, opts.extra, opts.out)
