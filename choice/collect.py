"""Route entirely from Qwen's next-token scores. Run every requested edit on the real module."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import digest
from routing.collect import require_frozen, router, embed, save_or_check
from routing.policy import Support
from oncall.policy import evidence, allocate, routes
from oncall.collect import settings
from oncall.compact import Packed
from .split import LOCK, sample
from .policy import BLANK, KEYS, canonical, make_prompt, choose, calls, GENERAL

GROUP = 128


def options(root, direct, routing, oncall):
    require_frozen(routing, direct)
    base = json.loads((oncall / "environment.json").read_bytes())
    if base != settings(routing, base["device"]):
        raise ValueError("Different specialist environment")
    if digest(oncall / "first.npz") != json.loads((oncall / "route-lock.json").read_bytes())["first"]:
        raise ValueError("Missing original routing decisions")
    with np.load(oncall / "first.npz", allow_pickle=False) as d:
        decisions = routes(router(routing), d["vectors"])
        if not np.array_equal(decisions, d["decisions"]):
            raise ValueError("Changed original ranking")
        slots, _ = allocate(decisions)
    pairs = [s.pair for s in slots]
    if len(pairs) != GENERAL:
        raise ValueError("Expected 16 saved tools")
    names, table, held = sample(root)
    checks = json.loads((oncall / "checked.json").read_bytes())
    if checks != [digest(oncall / f"{j:02}.npz") for j in range(GENERAL)]:
        raise ValueError("Saved tools changed")
    return names, table, held, pairs, base


def setup(cache, oncall, pairs, base):
    code = hashlib.sha256()
    for file in ("policy.py", "collect.py", "split.py"):
        code.update(Path(__file__).with_name(file).read_text(encoding="utf8").encode())
    return dict(
        environment=base,
        pairs=[list(p) for p in pairs],
        code=code.hexdigest(),
        sample=digest(LOCK),
        tools=digest(oncall / "checked.json"),
        original_order=digest(oncall / "first.npz"),
    )


def restore_tools(table, pairs, oncall):
    axis = None
    for j, pair in enumerate(pairs):
        with np.load(oncall / f"{j:02}.npz", allow_pickle=False) as rec:
            data = Support.make(rec, evidence(table, pair, j))
            edit, _ = data.replay(rec["steps"])
            if not np.array_equal(edit, rec["writer"]):
                raise ValueError("Stored coefficients disagree with the gate")
            packed = Packed.pack(data.basis, edit, axis)
            axis = packed.axis
            blank = Packed.pack(data.basis, np.zeros_like(edit), axis)
            yield packed, blank, data.adjusted.mu


def scores(machine, names, pairs, queries, order):
    keys = [machine.tokenizer.encode(c, add_special_tokens=False) for c in KEYS]
    if any(len(a) != 1 for a in keys) or len(set(a[0] for a in keys)) != len(keys):
        raise ValueError("Expected a unique token per option")
    outputs = machine.model.lm_head.weight[[k[0] for k in keys]]
    rows = []
    for i in range(0, len(queries), 16):
        machine.pace()
        batch = machine.encode([make_prompt(q, names, pairs, order) for q in queries[i : i + 16]])
        h = machine.core(**batch, use_cache=False).last_hidden_state[:, -1, :]
        rows.append((h @ outputs.T).double().cpu().numpy())
    machine.restored()
    return canonical(np.vstack(rows), order)


def classify(machine, labels, rows, tool):
    """Use identical batches and the same calibrated threshold in both conditions."""
    choices, original, mu = tool
    cols = []
    for version in (original, choices):
        pieces = []
        for i in range(0, len(rows), 16):
            m = machine.live(labels, rows[i : i + 16], version, version.coordinates)
            if not machine.restored() or not np.isfinite(m).all():
                raise ValueError("Invalid merged output")
            pieces.append(m.astype(np.float64) - mu)
        cols.append(np.concatenate(pieces) if pieces else np.array([], dtype=np.float64))
    return np.column_stack(cols)


def cached(stem, create, locked):
    """Commit each complete chunk independently to support clean interruption."""
    lock = stem.with_suffix(".json")
    if not stem.exists() and not lock.exists() and not locked:
        atomic_npz(stem, **create())
    if locked and not lock.exists():
        raise ValueError("Incomplete cache after freeze")
    state = dict(sha256=digest(stem))
    if not lock.exists() and not locked:
        save_or_check(lock, state)
    if state != json.loads(lock.read_bytes()):
        raise ValueError("Changed block")
    return state["sha256"]


def read_input(cache, n):
    with np.load(cache / "first.npz", allow_pickle=False) as f:
        primary = f["caller"]
    values = []
    for o in range(2):
        parts = []
        for i in range(0, n, GROUP):
            with np.load(cache / f"order{o}-{i:04}.npz", allow_pickle=False) as a:
                scores_ = a["scores"]
                if len(scores_) != min(GROUP, n - i) + int(i == 0):
                    raise ValueError("Wrong number of scores")
                parts.append(scores_)
        values.append(np.vstack(parts))
    return primary, np.stack(values)


def record(root, direct, routing, oncall, cache, device, pace=lambda: None):
    import torch

    names, table, held, pairs, base = options(root, direct, routing, oncall)
    if base["device"] != device:
        raise ValueError("Match the original training device")
    cache.mkdir(exist_ok=True, parents=True)
    save_or_check(cache / "environment.json", setup(cache, oncall, pairs, base))
    fixed = (cache / "complete.json").exists()
    questions = [q for i, q, y in held]
    machine = Machine(root, device, pace)
    tools = list(restore_tools(table, pairs, oncall))
    chooser = router(routing)
    seals = {}

    def put(name, create):
        seals[name] = cached(cache / name, create, fixed)

    with torch.inference_mode():
        put("first.npz", lambda: dict(caller=routes(chooser, embed(machine, questions))))
        for o in (0, 1):
            for i in range(0, len(questions), GROUP):
                items = ([BLANK] if i == 0 else []) + questions[i : i + GROUP]
                put(
                    f"order{o}-{i:04}.npz",
                    lambda items=items, o=o: dict(scores=scores(machine, names, pairs, items, o)),
                )
                print("Menu", o + 1, "through", i + len(questions[i : i + GROUP]), flush=True)
        primary, logits = read_input(cache, len(questions))
        selected = choose(logits, primary, pairs)
        save_or_check(cache / "choices.json", seals)
        for j, positions in enumerate(calls(selected)):
            labels = [names[n] for n in pairs[j]]
            items = [questions[i] for i in positions]
            put(
                f"tool-{j:02}.npz",
                lambda j=j, labels=labels, items=items, positions=positions: dict(
                    margins=classify(machine, labels, items, tools[j]),
                    positions=positions,
                    restored=machine.restored(),
                ),
            )
            print("Tool", j + 1, "completed", flush=True)
        save_or_check(cache / "complete.json", seals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    for v in ("direct", "routing", "oncall", "cache"):
        parser.add_argument(
            "--" + v, type=Path, default=Path("cache") / ("choice" if v == "cache" else v)
        )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pause", type=float, default=0.0)
    a = parser.parse_args()
    if not 0 <= a.pause <= 120:
        parser.error("Invalid pause")
    record(a.assets, a.direct, a.routing, a.oncall, a.cache, a.device, lambda: time.sleep(a.pause))
