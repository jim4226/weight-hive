"""Local, read-only CLI for Qwen-directed calls to the 16 saved tools."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from direct.core import pairs as original_pairs, load_rows, train_examples
from direct.run import Machine
from hive.intent_data import digest
from oncall.collect import settings
from oncall.play import Child
from oncall.policy import allocate, routes
from routing.collect import router, require_frozen, embed
from .collect import restore_tools, scores
from .policy import BLANK, GENERAL, choose


@dataclass(frozen=True)
class Menu:
    names: tuple
    pairs: tuple
    children: tuple

    def describe(self, k):
        if k == GENERAL:
            return "general"
        if not 0 <= k < GENERAL:
            raise ValueError("Unknown local tool.")
        return f"{k + 1:02} " + " / ".join(self.names[j] for j in self.pairs[k])


def bank(root, direct, routing, oncall, chooser):
    """No choice test caches, fresh requests, or test labels are required."""
    require_frozen(routing, direct)
    meta = json.loads((oncall / "environment.json").read_bytes())
    if meta != settings(routing, meta["device"]):
        raise ValueError("Changed archive environment.")
    if digest(oncall / "first.npz") != json.loads((oncall / "route-lock.json").read_bytes())["first"]:
        raise ValueError("Different creation stream.")
    with np.load(oncall / "first.npz", allow_pickle=False) as r:
        prior = routes(chooser, r["vectors"])
        if not np.array_equal(prior, r["decisions"]):
            raise ValueError("Different tool schedule.")
    pairs = tuple(t.pair for t in allocate(prior)[0])
    expected = json.loads((oncall / "checked.json").read_bytes())
    if len(pairs) != GENERAL or expected != [digest(oncall / f"{i:02}.npz") for i in range(GENERAL)]:
        raise ValueError("Invalid specialist archive.")
    train = load_rows(root, "train")
    jobs = original_pairs(train)
    table = [train_examples(train, g, i) for i, g in enumerate(jobs)]
    names = tuple(n for pair in jobs for n in pair)
    children = tuple(
        Child(tuple(names[k] for k in pair), packed, mu)
        for pair, (packed, _, mu) in zip(pairs, restore_tools(table, pairs, oncall), strict=True)
    )
    return Menu(names, pairs, children)


def dispatch(machine, menu, text, caller, choices):
    """Invoke exactly one bounded tool on agreement. Otherwise keep the original answer."""
    top = int(caller[0, 0])
    slot = int(choices["agree"][0])
    event = dict(
        first=menu.names[top],
        answer=menu.names[top],
        raw=[menu.describe(int(choices[k][0])) for k in ("raw0", "raw1")],
        calibrated=[menu.describe(int(choices[k][0])) for k in ("cal0", "cal1")],
        called=None,
    )
    if slot != GENERAL:
        child = menu.children[slot]
        index = child.predict(machine, text)
        event.update(
            answer=child.names[index],
            called=menu.describe(slot),
            changed_coefficients=int(np.count_nonzero(child.basis.coordinates)),
        )
    event["restored"] = machine.restored()
    return event


def classify(machine, menu, chooser, text):
    if not 0 < len(text.strip()) <= 800:
        raise ValueError("Expected 1 to 800 characters.")
    with machine.torch.inference_mode():
        caller = routes(chooser, embed(machine, [text]))
        logits = np.stack([scores(machine, menu.names, menu.pairs, [BLANK, text], o) for o in (0, 1)])
        selected = choose(logits, caller, menu.pairs)
        return dispatch(machine, menu, text, caller, selected)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    for key in ("direct", "routing", "oncall"):
        cli.add_argument("--" + key, type=Path, default=Path("cache") / key)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--query", action="append", help="One public example. Repeat for more.")
    cli.add_argument("--list", action="store_true", help="List tools without loading Qwen.")
    args = cli.parse_args()
    if not args.list and (not args.query or any(not 0 < len(q.strip()) <= 800 for q in args.query)):
        cli.error("Choose --list or give a public message of 1 to 800 characters with --query.")
    chooser = router(args.routing)
    menu = bank(args.assets, args.direct, args.routing, args.oncall, chooser)
    if args.list:
        for k in range(GENERAL + 1):
            print(menu.describe(k))
        return
    machine = Machine(args.assets, args.device, lambda: None)
    for q in args.query:
        print(json.dumps(classify(machine, menu, chooser, q)), flush=True)


if __name__ == "__main__":
    main()
