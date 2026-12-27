"""Try single-message negative feedback against the original Banking77 caller locally."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

from direct.core import load_rows, pairs, unit
from direct.run import Machine
from routing.collect import embed, require_frozen, router
from .policy import Learner


class Demo:
    def __init__(self, prototypes, names):
        if len(names) != len(prototypes) or len(set(names)) != len(names):
            raise ValueError("Expected a unique name per label")
        self.model = Learner(prototypes)
        self.names = tuple(names)
        self.undo = None

    def view(self, feature, op):
        """Apply to a copy of an issued guess. Retain only a single undo record."""
        if op not in ("no", "yes", "skip"):
            raise ValueError("Specify no, yes or skip.")
        if feature.shape != (1, self.model.parent.shape[1]):
            raise ValueError("Single message expected.")
        label = int(self.model.predict(feature)[0])
        frozen = int(self.model.predict(feature, strength=0)[0])
        if op != "skip":
            if op == "no":
                m = self.model
                self.undo = (label, m.n[label], m.total[label].copy(), m.recent[label].copy())
            guess = self.model.issue(feature)
            if int(guess[0]) != label:
                raise ValueError("Inconsistent call")
            self.model.update(np.array([op == "yes"], dtype=bool))
        return dict(
            original=self.names[frozen],
            current=self.names[label],
            after=self.names[int(self.model.predict(feature)[0])],
            rejections=int(self.model.n.sum()),
        )

    def margin(self, feature, issued):
        """Signed difference against the strongest alternative, not a probability."""
        weights, _ = self.model.params()
        row = self.names.index(issued)
        scores = np.einsum("d,kd->k", feature[0], weights, optimize=False)
        runner = int(np.argmax(np.where(np.arange(len(scores)) == row, -np.inf, scores)))
        return self.names[runner], float(scores[row] - scores[runner])

    def revert(self):
        if self.undo is None:
            return False
        k, n, v, x = self.undo
        self.model.n[k] = n
        self.model.total[k] = v
        self.model.recent[k] = x
        self.undo = None
        return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--routing", type=Path, default=Path("cache/routing"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = cli.parse_args()
    require_frozen(a.routing, a.direct)
    caller = router(a.routing)
    names = tuple(k for p in pairs(load_rows(a.assets, "train")) for k in p)
    machine = Machine(a.assets, a.device, lambda: None)
    state = Demo(caller.prototypes, names)
    print(
        "Local practice only. No banking actions. Enter public examples. Only a rejection changes weights."
    )
    print("Commands  :undo  :reset  :quit")
    for line in sys.stdin:
        text = line.strip()
        if text == ":quit":
            break
        if text == ":reset":
            state = Demo(caller.prototypes, names)
            print("Reset all corrections.", flush=True)
            continue
        if text == ":undo":
            print(
                "Undid the most recent rejection." if state.revert() else "Nothing to undo.",
                flush=True,
            )
            continue
        if not 0 < len(text) <= 800 or text.startswith(":"):
            print("Give one example of 1 to 800 characters, or :undo, :reset, :quit.", flush=True)
            continue
        with machine.torch.inference_mode():
            x = unit(embed(machine, [text]) - caller.center)
        a0 = state.view(x, "skip")
        alt, before = state.margin(x, a0["current"])
        print(f"Original  {a0['original']}    Current  {a0['current']}")
        print("Is the current answer right? Type yes, no or skip.", flush=True)
        for reply in sys.stdin:
            response = reply.strip().lower()
            if response == ":quit":
                return
            if response not in ("yes", "no", "skip"):
                print("Type yes, no, skip or :quit.", flush=True)
                continue
            a1 = state.view(x, response)
            _, after = state.margin(x, a0["current"])
            print(f"Score lead over {alt}   {before:+.4f} to {after:+.4f}   (not a probability)")
            print(
                f"After feedback on this example  {a1['after']}    Rejections  {a1['rejections']}",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
