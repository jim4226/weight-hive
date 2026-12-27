"""Freeze the follow-up rule first. Evaluate once on the unused MASSIVE families."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import REVISION, digest, normalized
from replication.data import tasks
from scope.capture import encode, load, recipe
from scope.data import (
    ARCHIVE,
    Entry,
    eligible,
    fingerprint,
    manifest,
    prior_texts,
    read_locales,
    split,
)
from scope.edits import Coordinates
from scope.fit import WIDTH, batch
from scope.gate import ask_tools, combine
from scope.reuse import features
from scope.selection import top_margin
from scope.study import check_lock, export, state_file, unpack, write_new

from .budget import calibrate, comparison, fold, selective, shuffle_within

HERE = Path(__file__).resolve().parent


def remaining(assets):
    data = read_locales(assets / ARCHIVE)
    seen = prior_texts(assets)
    labels, parts = split(data, seen)
    expected = json.loads((HERE.parent / "scope" / "split.json").read_bytes())
    if manifest(labels, parts) != expected:
        raise ValueError("Scope split changed")
    used = {a.source for rows in parts.values() for a in rows}
    legacy = {normalized(t.train[i].text) for t in tasks(assets) for i in t.used}
    reserve = [
        Entry(i, locale, stream[i][2], labels.index(stream[i][1]))
        for i in eligible(data, seen)
        if i not in used
        and data[0][i][0] == "train"
        and all(normalized(d[i][2]) not in legacy for d in data)
        for locale, stream in enumerate(data)
    ]
    if len(reserve) != 2448:
        raise ValueError("Unexpected reserve")
    return parts["base"], reserve


def from_archive(file):
    with file.open(newline="", encoding="utf8") as f:
        cases = list(csv.DictReader(f))
    return calibrate(
        *[
            np.array([fn(row[k]) for row in cases])
            for k, fn in [("margin", float), ("reuse", int), ("always_blend", int)]
        ]
    )


def design(args, items):
    original = args.prior / "selection.json"
    plan = check_lock(args.prior_cache, original)["plans"]["native"]["routing"]
    p = args.prior / "native.csv"
    summary = json.loads((args.prior / "summary.json").read_bytes())
    if summary["tasks"]["native"]["sha256"] != digest(p) or summary["lock"] != digest(original):
        raise ValueError("Prior score archive does not match its lock")
    h = hashlib.sha256()
    for file in ("budget.py", "reserve.py", "reserve.md", "../replication/data.py"):
        h.update((HERE / file).read_text(encoding="utf8").encode("utf8"))
    return dict(
        code=h.hexdigest(),
        calibration=digest(p),
        prior=digest(original),
        data=fingerprint(items),
        rows=len(items),
        families=len({v.source for v in items}),
        old=plan["selected"],
        mix=plan["always"]["mix"],
        boundary=from_archive(p),
    )


def locked_data(args, items):
    import torch

    args.cache.mkdir(exist_ok=True, parents=True)
    file = args.cache / "reserve.npz"
    info = file.with_suffix(".json")
    if not file.exists() and not info.exists():
        machine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))
        with torch.inference_mode():
            r, z = encode(machine, [row.text for row in items])
        atomic_npz(file, r=r, z=z)
        write_new(
            info,
            dict(
                recipe=recipe(),
                sha256=digest(file),
                checkpoint=REVISION,
                device=args.device,
                torch=str(torch.__version__),
                data=fingerprint(items),
            ),
        )
    return load(args.cache, "reserve", items)


def decide(model, plain, policy, b):
    """No reference labels enter this function. Compute selective predictions first."""
    x = features(b)
    source = b.group
    shared = model.system.model(x)
    w = policy["mix"]
    rule = policy["old"]
    tools = model.tools
    output, call = selective(shared, x, source, tools, w, policy["boundary"]["threshold"])
    old, old_call = selective(shared, x, source, tools, rule["mix"], rule["threshold"])
    old_weight, _ = selective(shared, x, source, tools, w, rule["threshold"])
    masked = shuffle_within(call, source, 2223)
    random = combine(shared, ask_tools(tools, x, source, masked), w, masked)
    all_rows = np.ones(len(x), dtype=bool)
    full = combine(shared, ask_tools(tools, x, source, all_rows), w, all_rows)
    prepared = ask_tools(fold(model.system.model, tools, w), x, source, all_rows)
    guesses = {}
    for name, scores in (
        ("selective", output),
        ("shared", shared),
        ("always", full),
        ("folded", prepared),
        ("previous", old),
        ("weight_only", old_weight),
        ("random", random),
    ):
        guesses[name], used = model.system.switch.call(scores.argmax(1), source)
        if name == "selective":
            lookups = used
    guesses["plain"] = plain(x).argmax(1)
    guesses["no_table"] = output.argmax(1)
    info = dict(
        call=call.astype(int),
        previous_call=old_call.astype(int),
        matched_call=masked.astype(int),
        lookup=lookups.astype(int),
    )
    return guesses, info, top_margin(shared), float(np.max(np.abs(full - prepared)))


def score(args, policy, base, rows):
    coords = Coordinates.fit(*load(args.prior_cache, "base", base), width=WIDTH)
    held = batch(rows, locked_data(args, rows), coords)
    model, plain, _, _ = unpack(state_file(args.prior_cache, "native"))
    target = held.y.argmax(1)
    family = np.array([e.source for e in rows])
    pred, flags, margins, drift = decide(
        model, plain, policy, type(held)(held.x, held.z, held.group, None)
    )
    pairs = [("selective", k) for k in pred if k != "selective"] + [("folded", "always")]
    diffs = comparison(pred, target, family, pairs)
    for a, b in pairs:
        diffs[a + "_minus_" + b]["families_changed"] = len(np.unique(family[pred[a] != pred[b]]))
    calls = {k: int(v.sum()) for k, v in flags.items()}
    stats = {k: int((v == target).sum()) for k, v in pred.items()}
    control = diffs["selective_minus_always"]
    alone = diffs["selective_minus_shared"]
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "reserve.csv"
    export(
        path, dict(family=family, locale=held.group, truth=target, margin=margins, **flags, **pred)
    )
    summary = dict(
        lock=digest(args.lock),
        decisions=digest(path),
        rows=len(rows),
        families=len(np.unique(family)),
        draws=10000,
        seed=27801,
        calls=calls,
        correct=stats,
        comparisons=diffs,
        max_fold_error=drift,
        economy_goal=bool(2 * calls["call"] <= len(rows) and control["low"] >= -0.005),
        accuracy_goal=bool(alone["change"] >= 0.01 and alone["low"] > 0),
    )
    write_new(args.out / "summary.json", summary)
    print(stats, calls, control)
    print("Economy", summary["economy_goal"], "Accuracy", summary["accuracy_goal"])


def main(args):
    if not 0 <= args.pause <= 120:
        raise ValueError("Invalid pause time")
    base, rows = remaining(args.assets)
    planned = design(args, rows)
    if args.action == "freeze":
        args.lock.parent.mkdir(exist_ok=True, parents=True)
        write_new(args.lock, planned)
        print("Locked", digest(args.lock), planned["boundary"])
        return
    if planned != json.loads(args.lock.read_bytes()) or args.out.exists():
        raise ValueError("Need matching lock and new output directory")
    score(args, planned, base, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "score"])
    for field, default in (
        ("assets", "assets"),
        ("cache", "cache/forwarding"),
        ("prior-cache", "cache/scope"),
        ("prior", "results/scope"),
        ("lock", "cache/forwarding/lock.json"),
        ("out", "runs/forwarding"),
    ):
        cli.add_argument("--" + field, type=Path, default=Path(default))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    main(cli.parse_args())
