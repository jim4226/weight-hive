"""Classify messages, building a small specialist for a recurring choice in RAM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from direct.core import load_rows, pairs, train_examples
from direct.run import Machine
from routing.collect import embed, require_frozen, router
from .compact import Packed
from .policy import Bank, evidence, prefer, routes, training


@dataclass(frozen=True)
class Child:
    names: tuple
    basis: Packed
    threshold: float

    def predict(self, model, text):
        margin = float(model.live(self.names, [text], self.basis, self.basis.coordinates)[0])
        if not model.restored() or not np.isfinite(margin):
            raise ValueError("Invalid merged call")
        return int(margin > self.threshold)


class Session:
    """User text triggers allocation but never supplies training labels or code."""

    def __init__(self, machine, chooser, names, table):
        self.machine = machine
        self.chooser = chooser
        self.names = names
        self.table = table
        self.bank = Bank(keep_visits=False)
        self.children = []

    def handle(self, text):
        if not 0 < len(text.strip()) <= 800:
            raise ValueError("Expected 1 to 800 characters.")
        with self.machine.torch.inference_mode():
            choices = routes(self.chooser, embed(self.machine, [text]))
            return self.decide(text, *map(int, choices[0]))

    def decide(self, text, top, runner, vote):
        before = len(self.bank.tools)
        slot = self.bank.step(top, runner)
        event = dict(
            visit=self.bank.age,
            caller=self.names[top],
            runner=self.names[runner],
            nearest=self.names[vote],
            answer=self.names[top],
            called=False,
        )
        if len(self.bank.tools) > before:
            pair = self.bank.tools[-1].pair
            labels = tuple(self.names[i] for i in pair)
            rows = evidence(self.table, pair, before)
            api, state = training(self.machine, labels, rows, before)
            axis = self.children[0].basis.axis if self.children else None
            packed = Packed.pack(api.basis, state["writer"], axis)
            child = Child(labels, packed, api.adjusted.mu)
            self.children.append(child)
            event.update(
                created=before,
                pair=labels,
                edited_coordinates=int(np.count_nonzero(packed.coordinates)),
                private_bytes=packed.private_bytes,
            )
        elif slot >= 0:
            event.update(slot=slot)
            if vote == runner:
                result = self.children[slot].predict(self.machine, text)
                picked = self.bank.tools[slot].pair[result]
                answer = prefer(top, runner, vote, picked)
                event.update(
                    visited=slot,
                    called=True,
                    answer=self.names[answer],
                    changed=answer != top,
                    restored=True,
                )
        return event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--direct", type=Path, default=Path("cache/direct"))
    parser.add_argument("--routing", type=Path, default=Path("cache/routing"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--query", action="append", help="One short example. Repeat for an ordered session."
    )
    a = parser.parse_args()
    if a.query and any(not 0 < len(q.strip()) <= 800 for q in a.query):
        parser.error("Each example should contain 1 to 800 characters.")
    require_frozen(a.routing, a.direct)
    train = load_rows(a.assets, "train")
    jobs = pairs(train)
    table = [train_examples(train, g, j) for j, g in enumerate(jobs)]
    machine = Machine(a.assets, a.device, lambda: None)
    session = Session(machine, router(a.routing), [s for p in jobs for s in p], table)
    if a.query:
        for q in a.query:
            print(json.dumps(session.handle(q)))
        return
    print(
        "Local Banking77 intent labels only. No actions. Use public examples. :quit exits.",
        file=sys.stderr,
    )
    for line in sys.stdin:
        q = line.strip()
        if q == ":quit":
            break
        if not 0 < len(q) <= 800:
            print("Use 1 to 800 characters.", file=sys.stderr)
            continue
        print(json.dumps(session.handle(q)), flush=True)


if __name__ == "__main__":
    main()
