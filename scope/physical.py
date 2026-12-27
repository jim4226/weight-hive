"""Replay the locked decisions with a real, temporary Qwen weight change.

Check both linear equivalence and exact restoration. No text, activations or
weights are written to the public result. The encoded cache is read only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from hive.live_check import merged
from hive.online_data import FeatureReader
from routing.collect import neutral

from .capture import BATCH, load
from .data import checked
from .edits import Batch, Coordinates
from .gate import activation, ask_tools, combine
from .reuse import features
from .selection import Decision, top_margin
from .study import PROBLEMS, check_lock, state_file, unpack, write_new

DIAGNOSTIC_FAMILIES = 64


def relative(a):
    return a - a.mean(1, keepdims=True)


def drift(a, b):
    err = np.abs(relative(a) - relative(b))
    if not np.isfinite(err).all():
        raise ValueError("Non-finite relative score")
    return float(err.max())


def altered(machine, coords, change, messages):
    """Set down_proj in memory, capture a fresh forward pass, restore it and check bits."""
    torch = machine.torch
    machine.restored()
    patch = torch.zeros_like(machine.weight)
    indices = torch.as_tensor(coords.slots, device=machine.dev)
    patch[:, indices] = torch.as_tensor(change, device=machine.dev, dtype=patch.dtype)
    if not bool(torch.isfinite(patch).all()):
        raise ValueError("A weight changed to a non-finite value")
    patches = []
    hidden = []
    with merged(machine.weight, patch):
        real = machine.weight - machine.original
        count = int(torch.count_nonzero(real))
        fraction = float(
            torch.linalg.vector_norm(real) / torch.linalg.vector_norm(machine.original)
        )
        if count == 0 or not np.isfinite(fraction):
            raise ValueError("Nothing changed or non-finite weight")
        with FeatureReader(machine.core) as read:
            for i in range(0, len(messages), BATCH):
                machine.pace()
                tokenized = machine.encode([neutral(q) for q in messages[i : i + BATCH]])
                x = read(tokenized)
                hidden.append(x.residual)
                patches.append(x.z)
                if (i + BATCH) % 1024 == 0:
                    print("Physical replay", i + BATCH, "of", len(messages), flush=True)
    restored = machine.restored()
    values = coords.encode(np.vstack(hidden), np.vstack(patches))
    return values, dict(
        changed_weights=count,
        relative_norm=fraction,
        restored=restored,
        patch_sha256=hashlib.sha256(patch.detach().cpu().numpy().tobytes()).hexdigest(),
    )


def compare_compact(head, tools, model, before, after, policy, expected):
    """Evaluate specialist heads only on calls triggered by the physically edited scores."""
    shared = head(after.x)
    direct = model.system.model(features(before))
    rule = policy["routing"]["selected"]
    calls = activation(top_margin(shared), rule["threshold"])
    local = ask_tools(tools, features(after), after.group, calls)
    mixed = combine(shared, local, rule["mix"], calls)
    equivalent = combine(
        direct, ask_tools(model.tools, features(before), before.group, calls), rule["mix"], calls
    )
    actions, exceptions = model.system.switch.call(mixed.argmax(1), before.group)
    return dict(
        cases=len(before),
        classifier_calls=int(calls.sum()),
        lookup_calls=int(exceptions.sum()),
        max_shared_score_error=drift(shared, direct),
        max_combined_score_error=drift(mixed, equivalent),
        shared_mismatches=int((shared.argmax(1) != expected["semantic"]).sum()),
        call_mismatches=int((calls != expected["ask"]).sum()),
        lookup_mismatches=int((exceptions != expected["exception"]).sum()),
        semantic_mismatches=int((mixed.argmax(1) != expected["semantic_after"]).sum()),
        action_mismatches=int((actions != expected["adaptive"]).sum()),
    )


def bank_diagnostic(machine, coords, state, policy, messages, before, expected, chosen):
    """Use a random set of families. Make the shared prediction before a second edit."""
    _, _, head, bank = state
    rule = Decision.parse(policy["placement"]["rules"]["learned"])
    prog = rule.compile(bank)
    patch = coords.raw_delta(head.w, prog.shared)
    qs = [messages[i] for i in chosen]
    current = before.group[chosen]
    (x, _), info = altered(machine, coords, patch, qs)
    shared = head(x)
    calls = (top_margin(shared) <= rule.threshold()) & np.any(prog.tools != 0, axis=(1, 2))[current]
    final = shared.copy()
    trace = {}
    for lang in np.unique(current[calls]):
        select = (current == lang) & calls
        pair = coords.raw_delta(head.w, prog.shared + prog.tools[lang])
        (view, _), trace[str(lang)] = altered(
            machine, coords, pair, [messages[i] for i in chosen[select]]
        )
        final[select] = head(view)
    predicted, mask = prog.run(head(before.x[chosen]), before.z[chosen], current, rule.threshold())
    return dict(
        cases=len(chosen),
        shared=info,
        calls=int(calls.sum()),
        tools=trace,
        max_score_error=drift(final, predicted),
        call_mismatches=int((mask != calls).sum()),
        archived_call_mismatches=int((expected["bank_call"][chosen] != calls).sum()),
        decision_mismatches=int((final.argmax(1) != expected["edit_learned"][chosen]).sum()),
    )


def read_decisions(path, items):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(items) or any(
        (int(a["family"]), int(a["locale"])) != (q.source, q.region)
        for a, q in zip(rows, items, strict=True)
    ):
        raise ValueError("Numeric results out of order")
    return {
        k: np.array([int(r[k]) for r in rows])
        for k in (
            "semantic",
            "semantic_after",
            "ask",
            "exception",
            "adaptive",
            "edit_learned",
            "bank_call",
        )
    }


def run(assets, cache, lock, results, out, device, pause):
    import torch

    if out.exists() or not 0 <= pause <= 120:
        raise ValueError("Use a new output and a finite pause in [0,120]")
    frozen = check_lock(cache, lock)
    _, data = checked(assets)
    coords = Coordinates.fit(*load(cache, "base", data["base"]), width=1024)
    items = data["hold"]
    group = np.array([entry.region for entry in items])
    old = Batch(*coords.encode(*load(cache, "hold", items)), group, None)
    qs = [a.text for a in items]
    family = np.array([a.source for a in items])
    chosen = np.random.default_rng(13571).choice(
        np.unique(family), size=DIAGNOSTIC_FAMILIES, replace=False
    )
    rows = np.flatnonzero(np.isin(family, chosen))
    machine = Machine(assets, device, lambda: time.sleep(pause))
    evidence = dict(
        lock=digest(lock),
        device=device,
        torch=str(torch.__version__),
        families=DIAGNOSTIC_FAMILIES,
        patches={},
        tasks={},
    )
    recorded = {}
    with torch.inference_mode():
        for name in PROBLEMS:
            state = unpack(state_file(cache, name))
            policy = frozen["plans"][name]
            model = state[0]
            expected = read_decisions(results / f"{name}.csv", items)
            head, change, tools = model.compiled(coords)
            key = hashlib.sha256(change.tobytes()).hexdigest()
            if key not in recorded:
                print("Replaying", name, flush=True)
                (x, z), weights = altered(machine, coords, change, qs)
                recorded[key] = Batch(x, z, group, None)
                evidence["patches"][key] = weights
            metrics = compare_compact(head, tools, model, old, recorded[key], policy, expected)
            bank = bank_diagnostic(machine, coords, state, policy, qs, old, expected, rows)
            print(name, metrics, "placement discrepancies", bank["decision_mismatches"], flush=True)
            evidence["tasks"][name] = dict(patch=key, hybrid=metrics, placement=bank)
        evidence["original_restored"] = machine.restored()
    check_lock(cache, lock)
    write_new(out, evidence)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/scope"))
    cli.add_argument("--lock", type=Path, default=Path("cache/scope/lock.json"))
    cli.add_argument("--results", type=Path, default=Path("runs/scope"))
    cli.add_argument("--out", type=Path, default=Path("runs/scope/physical.json"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    a = cli.parse_args()
    run(a.assets, a.cache, a.lock, a.results, a.out, a.device, a.pause)
