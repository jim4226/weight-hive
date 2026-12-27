"""Choose a policy before test encoding, then compare it with deterministic controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import digest
from scope.capture import load
from scope.edits import Head
from scope.gate import ask_tools, combine
from scope.reuse import features
from scope.study import sources, write_new

from . import minds
from .budget import shuffle_within
from .learning import (
    Ensemble,
    apply,
    as_batch,
    conventional,
    early,
    joint,
    patch_bank,
    place,
    transform,
)
from .speech_stats import summarize
from .vote import self_route

HERE = Path(__file__).resolve().parent
STATE = "placement.npz"
STRENGTH = (0.0, 0.25, 0.5, 1.0, 2.0)
REG = (0.0005, 0.005, 0.05)
PENALTY = 0.05


def signature(cache):
    h = hashlib.sha256()
    for f in (
        "speech_study.py",
        "speech_stats.py",
        "speech_protocol.md",
        "learning.py",
        "vote.py",
        "budget.py",
        "minds.py",
        "speech_capture.py",
        "../hive/live_check.py",
    ):
        h.update((HERE / f).read_text(encoding="utf8").encode("utf8"))
    return dict(
        inputs={k: digest(cache / (k + ".npz")) for k in ("fit", "tune")},
        upstream=sources(),
        code=h.hexdigest(),
        state=digest(cache / STATE),
    )


def validate(lock, cache):
    content = json.loads(lock.read_bytes())
    if content["basis"] != signature(cache):
        raise ValueError("Frozen source, fit features or model weights changed")
    return content


def pack(target, tag, system):
    heads = [system.common, *system.tools]
    target[tag + "_w"] = np.stack([e.w for e in heads])
    target[tag + "_b"] = np.stack([e.bias for e in heads])
    target[tag + "_fraction"] = np.array(system.influence)


def unpack(data, tag):
    heads = [Head(w, b) for w, b in zip(data[tag + "_w"], data[tag + "_b"], strict=True)]
    return Ensemble(heads[0], tuple(heads[1:]), float(data[tag + "_fraction"]))


def inputs(root, cache):
    labels, locales, p = minds.load(root)
    ids = minds.rows(root)[3]
    mask = early(p["fit"], ids)
    raw = load(cache, "fit", p["fit"])
    return labels, locales, p, ids, mask, transform(raw, mask), raw


def choose(train, tune, n_groups):
    """Select on the training-side split with no access to final activations."""
    grid = []
    champions = {}
    t = features(tune)
    for a in STRENGTH:
        for reg in REG:
            model = joint(train, n_groups, a, reg)
            correct = int((model.always(t, tune.group).argmax(1) == tune.y.argmax(1)).sum())
            key = (correct, -a, -reg)
            row = dict(local_strength=a, penalty=reg, correct=correct)
            grid.append(row)
            for tag in ["joint", "pooled_tuned"] if a == 0 else ["joint"]:
                if tag not in champions or key > champions[tag][0]:
                    champions[tag] = (key, row, model)
            print("Validation", row, flush=True)
    return grid, champions


def freeze(a):
    cache = a.cache
    if a.lock.exists() or any((cache / n).exists() for n in ("hold.npz", "hold.json", STATE)):
        raise FileExistsError("Freeze on training features only and use a new lock")
    labels, codes, p, _, mask, coords, raw = inputs(a.root, cache)
    train = as_batch(coords, raw, p["fit"], len(labels))
    tune = as_batch(coords, load(cache, "tune", p["tune"]), p["tune"], len(labels))
    count = len(codes)
    order = list(range(count))
    head, bank = patch_bank(train, mask, count, PENALTY)
    values = {"head": head.w, "bias": head.bias, "updates": bank}
    plan = dict(
        early=int(mask.sum()), late=int((~mask).sum()), n_sources=count, order=codes, history={}
    )
    for kind in ("count", "squared"):
        assignments, history = place(head, bank, tune, order, kind)
        values[kind] = assignments
        plan["history"][kind] = history
    machine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    assignments, history = self_route(machine, coords, head, bank, tune, order)
    values["self"] = assignments
    plan["history"]["self"] = history
    plan["route_device"] = a.device
    plan["restored"] = machine.restored()
    del machine
    for name, events in plan["history"].items():
        print(name, values[name].tolist(), flush=True)
    conventional_model = conventional(train, count)
    pack(values, "fixed", conventional_model)
    plan["fixed"] = conventional_model.cutoff(features(tune), tune.group)
    plan["grid"], best = choose(train, tune, count)
    plan["chosen"] = {}
    for tag, (_, rule, model) in best.items():
        plan["chosen"][tag] = rule
        pack(values, tag, model)
    plan["joint"] = best["joint"][2].cutoff(features(tune), tune.group)
    atomic_npz(cache / STATE, **values)
    a.lock.parent.mkdir(exist_ok=True, parents=True)
    plan["basis"] = signature(cache)
    write_new(a.lock, plan)
    print("Fixed rule", plan["fixed"], "Joint rule", plan["joint"])
    print("Selection", plan["chosen"], "Locked", digest(a.lock))


def predict(data, query, plan):
    """Only cached input features and locale IDs are accessible here."""
    if query.y is not None:
        raise ValueError("Targets must be withheld")
    votes, calls = {}, {}
    head = Head(data["head"], data["bias"])
    bank = data["updates"]
    for tag, rule in (
        ("initial", 0),
        ("write", 1),
        ("call", 2),
        ("count", None),
        ("squared", None),
        ("self", None),
    ):
        assigned = np.full(len(bank), rule) if rule is not None else data[tag]
        scores, calls[tag] = apply(head, bank, query, assigned)
        votes[tag] = scores.argmax(1)
    x, g = features(query), query.group
    fixed = unpack(data, "fixed")
    s = fixed.common(x)
    votes["shared"] = s.argmax(1)
    scores, calls["selective"] = fixed.selective(x, g, plan["fixed"])
    votes["selective"] = scores.argmax(1)
    calls["random"] = shuffle_within(calls["selective"], g, 2223)
    admin = ask_tools(fixed.tools, x, g, calls["random"])
    votes["random"] = combine(s, admin, fixed.influence, calls["random"]).argmax(1)
    # The unrestricted comparison runs both heads. Also check direct compilation.
    calls["always"] = np.ones(len(x), dtype=bool)
    every = ask_tools(fixed.tools, x, g, calls["always"])
    votes["always"] = combine(s, every, fixed.influence, calls["always"]).argmax(1)
    folded = fixed.always(x, g).argmax(1)
    if not np.array_equal(folded, votes["always"]):
        raise ValueError("An unrestricted decision changed after folding")
    votes["pooled_tuned"] = unpack(data, "pooled_tuned").common(x).argmax(1)
    model = unpack(data, "joint")
    joint_output, calls["joint"] = model.selective(x, g, plan["joint"])
    votes["joint"] = joint_output.argmax(1)
    votes["joint_always"] = model.always(x, g).argmax(1)
    return votes, calls


def score(a):
    if a.out.exists():
        raise FileExistsError("Use a new output file")
    plan = validate(a.lock, a.cache)
    names, codes, p, ids, _, coords, _ = inputs(a.root, a.cache)
    rows = p["hold"]
    query = as_batch(coords, load(a.cache, "hold", rows), rows, len(names), labels=False)
    with np.load(a.cache / STATE, allow_pickle=False) as data:
        guesses, calls = predict(data, query, plan)
    targets = np.array([e.label for e in rows])
    clusters = np.array([ids[r.source] for r in rows])
    result = summarize(guesses, calls, targets, clusters, query.group, codes)
    result["lock"] = digest(a.lock)
    result["test_features"] = digest(a.cache / "hold.npz")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write_new(a.out, result)
    print(result["correct"], result["calls"], result["goals"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["freeze", "score"])
    for name, default in (
        ("assets", "assets"),
        ("root", "cache/minds"),
        ("cache", "cache/speech"),
        ("lock", "cache/speech/lock.json"),
        ("out", "runs/speech/summary.json"),
    ):
        cli.add_argument("--" + name, type=Path, default=Path(default))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    args = cli.parse_args()
    if not 0 <= args.pause <= 120:
        raise ValueError("Invalid pause")
    (freeze if args.stage == "freeze" else score)(args)
