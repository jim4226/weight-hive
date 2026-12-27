"""Install selected edits in the actual transformer and check all held-out actions."""

import hashlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from scope.capture import encode, load
from scope.edits import Head
from scope.physical import altered, drift
from scope.study import write_new

from .learning import apply, as_batch
from .rotate import arguments, checked, routes
from .speech_study import STATE, inputs


def needed(bank, group, strategies):
    """Share a forward pass only when the required weight and the record match."""
    schedule = {}
    assignment = defaultdict(dict)
    for name, policy in strategies.items():
        if name == "write":
            continue
        shared = bank[policy == 1].sum(0)
        for r in range(len(bank)):
            delta = shared + bank[r] if policy[r] == 2 else shared
            key = hashlib.sha256(delta.tobytes()).hexdigest()
            if key not in schedule:
                schedule[key] = (delta, np.zeros(len(group), dtype=bool))
            schedule[key][1][:] |= group == r
            assignment[name][r] = key
    return schedule, dict(assignment)


def run(a):
    if a.out.exists() or not 0 <= a.pause <= 120:
        raise ValueError("Expected a new output path and finite pause")
    archive = checked(a)
    names, _, data, _, _, coords, _ = inputs(a.root, a.cache)
    items = data["hold"]
    old = as_batch(coords, load(a.cache, "hold", items), items, len(names), labels=False)
    with np.load(a.cache / STATE, allow_pickle=False) as f:
        head = Head(f["head"], f["bias"])
        bank = f["updates"]
        choices = routes(archive, f)
    schedule, assignment = needed(bank, old.group, choices)
    expected = {}
    actual = {}
    report = dict(
        lock=digest(a.lock),
        order=digest(a.record),
        rows=len(items),
        device=a.device,
        checks={},
        patches={},
    )
    for k in assignment:
        expected[k] = apply(head, bank, old, choices[k])[0]
        actual[k] = np.full_like(expected[k], np.nan)
    machine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    report["torch"] = str(machine.torch.__version__)
    with machine.torch.inference_mode():
        for number, (key, (delta, mask)) in enumerate(schedule.items(), 1):
            messages = [items[i].text for i in np.flatnonzero(mask)]
            print("Pass", number, "of", len(schedule), "requests", len(messages), flush=True)
            if np.any(delta):
                change = coords.raw_delta(head.w, delta)
                (x, _), meta = altered(machine, coords, change, messages)
            else:
                x, _ = coords.encode(*encode(machine, messages))
                meta = dict(changed_weights=0, relative_norm=0.0, restored=machine.restored())
            report["patches"][key] = dict(rows=len(messages), **meta)
            scores = head(x)
            for tag, task in assignment.items():
                use = np.isin(old.group, [g for g, w in task.items() if w == key])
                if np.any(use & ~mask) or np.isfinite(actual[tag][use]).any():
                    raise ValueError("Invalid shared replay schedule")
                actual[tag][use] = scores[use[mask]]
    for mode, values in actual.items():
        if not np.isfinite(values).all():
            raise ValueError("Some requests were not replayed")
        mismatches = int((values.argmax(1) != expected[mode].argmax(1)).sum())
        mapping = assignment[mode]
        report["checks"][mode] = dict(
            rows=len(items),
            different=mismatches,
            changed_rows=int(
                sum(report["patches"][mapping[g]]["changed_weights"] > 0 for g in old.group)
            ),
            max_relative_logit_drift=drift(values, expected[mode]),
            patch_by_locale=[mapping[g] for g in range(len(bank))],
        )
        print(mode, "disagreements", mismatches, "of", len(items), flush=True)
    report["original_restored"] = machine.restored()
    checked(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(a.out, report)


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--out", type=Path, default=Path("runs/speech/physical.json"))
    run(parser.parse_args())
