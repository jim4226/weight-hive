"""Record batched first passes and replay prefix allocation with a shared Qwen model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from direct.run import Machine, atomic_npz, configuration
from hive.intent_data import digest
from routing.collect import embed, require_frozen, router, save_or_check
from .policy import allocate, evidence, routes, training
from .split import LOCK, verified


def revision():
    h = hashlib.sha256()
    for p in ("policy.py", "collect.py", "split.py"):
        h.update(Path(__file__).with_name(p).read_text(encoding="utf8").encode())
    return h.hexdigest()


def record_tool(machine, labels, rows, slot, samples, path):
    api, state = training(machine, labels, rows, slot)
    # After birth the tool is fixed. No test labels enter a model call.
    probe = samples or [rows[0][1]]
    q = machine.features(probe, labels)
    margins = machine.live(labels, probe[:1], api.basis, state["writer"])
    atomic_npz(path, **state, query=q.z, qres=q.residual, actual=margins, restored=machine.restored())


def settings(routing, device):
    return {
        **configuration(device),
        "oncall": revision(),
        "routing_file": digest(routing / "frozen.json"),
        "split_file": digest(LOCK),
    }


def collect(root, direct, routing, cache, device, pace=lambda: None):
    import torch

    require_frozen(routing, direct)
    if json.loads((direct / "environment.json").read_bytes()) != configuration(device):
        raise ValueError("Use the original model and compute environment")
    cache.mkdir(exist_ok=True, parents=True)
    save_or_check(cache / "environment.json", settings(routing, device))
    names, table, rows = verified(root)
    questions = [q for _, q, _ in rows]
    chooser = router(routing)
    machine = Machine(root, device, pace)
    with torch.inference_mode():
        path = cache / "first.npz"
        if not path.exists():
            if (cache / "route-lock.json").exists():
                raise ValueError("Missing routes")
            x = embed(machine, questions)
            atomic_npz(path, vectors=x, decisions=routes(chooser, x))
        save_or_check(cache / "route-lock.json", {"first": digest(path)})
        with np.load(path, allow_pickle=False) as f:
            choices = routes(chooser, f["vectors"])
            if not np.array_equal(choices, f["decisions"]):
                raise ValueError("Changed first pass")
        tools, slots = allocate(choices)
        print("Locked requests", len(slots), "tools", len(tools), flush=True)
        hashes = []
        for j, t in enumerate(tools):
            target = cache / f"{j:02}.npz"
            if not target.exists():
                if (cache / "checked.json").exists():
                    raise ValueError("Missing tool")
                record_tool(
                    machine,
                    [names[k] for k in t.pair],
                    evidence(table, t.pair, j),
                    j,
                    [questions[i] for i in t.uses],
                    target,
                )
            hashes.append(digest(target))
            print("Checked", j + 1, "of", len(tools), flush=True)
        save_or_check(cache / "checked.json", hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--routing", type=Path, default=Path("cache/routing"))
    cli.add_argument("--cache", type=Path, default=Path("cache/oncall"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    a = cli.parse_args()
    if a.pause < 0:
        cli.error("Need a nonnegative pause")
    collect(a.assets, a.direct, a.routing, a.cache, a.device, lambda: time.sleep(a.pause))
