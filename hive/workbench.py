"""Small, in-memory branches for interactive intent classification.

The benchmark does not use this interface. Only mutable rows and counts are
copied. All workspaces share the same encoder and original class prototypes.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .compare import ACTIVE, WIDTH
from .heads import Heads

CAPACITY = 6
NAME = re.compile(r"[a-z][a-z0-9_-]{0,23}")
HELP = (
    ":fork <name> makes and selects a copy. :use <name> switches to it. "
    ":compare <request> reads all copies without learning. :undo rolls back the "
    "last accepted change. :copies lists them, :drop <name> removes an inactive "
    "copy, :reset clears this copy, :state lists counts, :quit exits. "
    "All changes stay in this session."
)


@dataclass
class Restore:
    group: str
    slot: int
    value: object
    count: int


def fork(parent):
    """Copy adaptive state only, never a pending example or model weights."""
    if parent.pending is not None:
        raise ValueError("Resolve the current prediction first.")
    child = Heads(parent.parent, guard=parent.guard, labels=parent.labels, groups=parent.groups)
    for group, origin in parent.tools.items():
        child.tools[group].sums[:] = origin.sums
        child.tools[group].counts[:] = origin.counts
    return child


class Workbench:
    def __init__(self, base):
        self.copies = {"main": base}
        self.active = "main"
        self.backups = {}

    @property
    def current(self):
        return self.copies[self.active]

    def _idle(self):
        if self.current.pending is not None:
            raise ValueError("Resolve the current prediction first.")

    def checkpoint(self):
        """Keep an exact old row before one confirmed, interactive write."""
        item = self.current.pending
        if item is None or len(item[1]) != 1:
            raise ValueError("Expected exactly one pending guess.")
        answer = int(item[1][0])
        if not 0 <= answer < ACTIVE:
            return
        block, slot = divmod(answer, WIDTH)
        group = self.current.groups[block]
        tool = self.current.tools[group]
        self.backups[self.active] = Restore(
            group, slot, tool.sums[slot].copy(), int(tool.counts[slot])
        )

    def command(self, op, name=""):
        self._idle()
        if op in (":fork", ":use", ":drop"):
            if not NAME.fullmatch(name):
                raise ValueError(
                    "Use 1 to 24 lowercase letters, digits, dashes or underscores. Start with a letter."
                )
            if op == ":fork":
                if name in self.copies:
                    raise ValueError("Name already in use.")
                if len(self.copies) >= CAPACITY:
                    raise ValueError("Six copies already in memory. Drop an inactive copy first.")
                self.copies[name] = fork(self.current)
                self.active = name
                return f"Created and selected {name}."
            if name not in self.copies:
                raise ValueError("Unknown copy. Use :copies to list names.")
            if op == ":use":
                self.active = name
                return f"Selected {name}."
            if name == self.active or name == "main":
                raise ValueError("Keep the active copy and main. Switch to another copy first.")
            self.copies.pop(name).reset()
            self.backups.pop(name, None)
            return f"Dropped {name}."
        if name:
            raise ValueError("Unknown command or unexpected argument. Type :help.")
        if op == ":reset":
            self.current.reset()
            self.backups.pop(self.active, None)
            return f"Cleared {self.active}, including its warm start."
        if op == ":undo":
            saved = self.backups.pop(self.active, None)
            if saved is None:
                return "No interactive write to undo here."
            head = self.current.tools[saved.group]
            head.sums[saved.slot] = saved.value
            head.counts[saved.slot] = saved.count
            return f"Restored the previous row in {self.active}."
        if op == ":copies":
            return " | ".join(
                f"{name}{' (active)' if name == self.active else ''}" for name in self.copies
            )
        if op == ":help":
            return HELP
        raise ValueError("Unknown command. Type :help.")

    def compare(self, features, forced=None):
        self._idle()
        if len(features) != 1:
            raise ValueError("Compare one request at a time.")
        answers = {}
        for name, bank in self.copies.items():
            pred = bank.call(forced, features) if forced else bank.predict(features)
            answers[name] = bank.labels[int(pred[0])]
        return answers

    def release(self):
        """Drop branches and undo history. The caller owns the original."""
        for k, bank in self.copies.items():
            if k != "main":
                bank.reset()
        self.backups.clear()
        self.copies = {"main": self.copies["main"]}
        self.active = "main"
