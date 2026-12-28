"""Independent pre-grading checks for sealed probation trajectories.

Run from the repository root with python -B tools/verify_probation_runs.py.
Use --self-test to run only generated examples without reading any study data.

The archives do not contain numerical weight vectors. For a fixed backbone and
orientation, the ordered list of tasks fitted into a parent determines its
task edit. A clone is the same fit with its own task appended. The student
directions cannot change the registered A/B numerator. We can therefore check
repeated predictions and practice counts for identical fits wherever observed.
Agreement cannot establish equality of unrecorded weights or check an answer
that has only one observation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from probation import fresh, predict  # noqa: E402
from prospect import plan, seal, tasks  # noqa: E402

ARMS = ("checked", "rescue", "wait", "probation", "private", "count", "student", "future")
NAMES = ARMS + ("base", "fork", "local48")
DELAY = {"wait", "probation", "count", "student", "future"}
KEEP, SHARE, FORK = range(3)
FIELDS = {"paths", "kept", "probes", "first", "parent", "end", "cap", "shadows"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def masks(data, panel, order, widths):
    def valid(keys):
        return np.arange(32) < np.array([widths.get(k, 0) for k in keys])[:, None]

    n = len(NAMES)
    require(len(order) == 44 and len(panel) == 11, "Schedule size")
    require(set(order) | set(panel) == set(plan.STUDY), "Schedule partition")
    require(
        data["paths"].shape == (len(ARMS), 44, 13) and data["paths"].dtype == np.int16,
        "Decision layout",
    )
    kept = data["kept"]
    require(kept.shape == (n, 44) and kept.dtype == np.uint8 and kept.max() <= 1, "Serving mask")
    pending = data["paths"][ARMS.index("probation"), :, 1] == SHARE
    pending[-1] = False
    shadows = pending[:, None, None, None] & valid(panel)
    for name, shape, mask in [
        ("probes", (n, 5, 11, 32), valid(panel)),
        ("shadows", (44, 2, 11, 32), shadows),
        *[(k, (n, 44, 32), valid(order)) for k in ("first", "end", "cap", "parent")],
    ]:
        values = data[name]
        require(
            values.shape == shape
            and values.dtype == np.uint8
            and values.max() <= 2
            and np.all((values != 2) == mask),
            "Wrong values or padding in " + name,
        )


def decision(tag, row, last):
    """Derive both scopes and which offers could receive a next-task score."""
    vote, scope = map(int, row[:2])
    base, edited, past, replay = map(int, row[2:6])
    local_before, local_after, past_before, past_after = map(int, row[6:10])
    terminal, old, new = map(int, row[10:])
    require(
        vote in (KEEP, SHARE, FORK) and all(0 <= v <= 16 for v in row[2:10]),
        "Invalid vote or count",
    )
    if tag == "count":
        menu = base + past, edited + replay, edited + past
        require(vote == int(np.argmax(menu)), "Incorrect count rule")
    if vote == KEEP or local_after <= local_before:
        expected = KEEP
    elif vote == FORK or tag == "private":
        expected = FORK
    elif past_after < past_before:
        expected = KEEP if tag == "checked" else FORK
    else:
        expected = SHARE
    require(scope == expected, "Initial veto or rescue")
    pending = scope == SHARE and tag in DELAY
    if not last and (pending or tag == "future"):
        require(0 <= min(old, new) <= max(old, new) <= 16, "Missing next-task counts")
    else:
        require((old, new) == (-1, -1), "Unexpected next-task counts")
    if pending:
        expected = SHARE if not last and (tag == "wait" or new > old) else FORK
    require(terminal == expected, "Incorrect promotion or unresolved final offer")


def gain(row):
    return int(row[3] - row[2] + row[7] - row[6])


class Verification:
    """Accumulate repeated observations within one model, including across folds."""

    def __init__(self):
        self.observations = {}
        self.repeats = 0

    def match(self, kind, key, value):
        index = kind, key
        if index in self.observations:
            self.repeats += 1
            require(self.observations[index] == value, "Inconsistent " + kind)
        else:
            self.observations[index] = value

    def episode(self, data, spec, widths):
        fold, seed, flip, panel, order = spec
        masks(data, panel, order, widths)
        paths = dict(zip(ARMS, data["paths"], strict=True))
        wait, rescue = paths["wait"], paths["rescue"]
        require(np.array_equal(wait[:, :10], rescue[:, :10]), "Wait altered the next fit or vote")
        require(
            np.array_equal(wait[:-1, 10], rescue[:-1, 10]), "Wait and rescue diverged before 44"
        )
        require(
            np.array_equal(paths["student"][0, :10], paths["future"][0, :10]),
            "Next-task reward affected the first vote",
        )
        replays = [plan.replay(fold, seed, order, t) for t in range(len(order))]
        replay_counts = {}

        def answer(task, state, values):
            self.match("answer for a repeated fit", (flip, task, state), values.tobytes())

        def held(state, batch):
            for task, values in zip(panel, batch, strict=True):
                answer(task, state, values)

        for index, tag in enumerate(NAMES):
            parents, clones, ranks = [()], {}, {}
            queued = None
            for t, task in enumerate(order):
                # Read every arrival and checkpoint BEFORE resolving the previous offer.
                answer(task, parents[-1], data["first"][index, t])
                if t in plan.CHECKS:
                    held(parents[-1], data["probes"][index, plan.CHECKS.index(t)])
                state = queued if queued is not None else parents[-1]
                queued = None
                if tag not in ARMS:
                    if tag == "fork":
                        # Private never moves its parent. Its two check blocks
                        # independently reconstruct the control's 32-row rank.
                        clones[task] = (task,)
                        ranks[t] = gain(paths["private"][t])
                    elif tag == "local48":
                        clones[task] = (-1, task)  # Different support from every 16-row fit.
                    parents.append(state)
                    continue

                row = paths[tag][t]
                decision(tag, row, t == 43)
                if t == 1:
                    # The first replay exhausts the previous task's two 16-row
                    # blocks. Either deployment scope retained its candidate.
                    first = paths[tag][0]
                    offset = int(first[10] != KEEP)
                    require(
                        row[4] == first[2 + offset] and row[8] == first[6 + offset],
                        "The first replay differs from the stored task checks",
                    )
                candidate = state + (task,)
                for offset, fit in enumerate((state, candidate)):
                    self.match(
                        "current-task checks",
                        (flip, task, fit),
                        (int(row[2 + offset]), int(row[6 + offset])),
                    )
                    if row[11] != -1:
                        self.match(
                            "next-task checks", (flip, order[t + 1], fit), int(row[11 + offset])
                        )
                    if tag == "probation" and row[1] == SHARE and t < 43:
                        held(fit, data["shadows"][t, offset])
                    # The previous tasks and their row indices are fixed at a
                    # given step. Only the state serving each one may differ.
                    routed = tuple(clones.get(k, fit) for k, _ in replays[t])
                    counts = int(row[4 + offset]), int(row[8 + offset])
                    require(max(counts) <= len(routed), "Too many replay passes")
                    require(
                        replay_counts.setdefault((t, routed), counts) == counts,
                        "Different replay counts under the same routes",
                    )
                exposed = sum(k not in clones for k, _ in replays[t])
                require(
                    max(abs(row[5] - row[4]), abs(row[9] - row[8])) <= exposed,
                    "Replay changed a protected specialist",
                )
                if tag not in ("count", "student", "future"):
                    menu = int(row[2] + row[4]), int(row[3] + row[5]), int(row[3] + row[4])
                    self.match("model vote", (flip, state, menu), int(row[0]))
                if row[10] == FORK:
                    clones[task] = candidate
                    ranks[t] = gain(row)
                elif row[10] == SHARE:
                    if tag in DELAY:
                        queued = candidate
                    else:
                        state = candidate
                parents.append(state)

            require(queued is None, "Final pending offer escaped")
            if tag == "rescue":
                immediate = parents
            if tag == "wait":
                require(parents[1:] == immediate[:-1], "Wait is not a one-step delay")
                if rescue[-1, 1] == SHARE:
                    require(clones.get(order[-1]) == immediate[-1], "Lost pending final specialist")
            final = parents[-1]
            held(final, data["probes"][index, -1])
            served = set(sorted(ranks, key=lambda t: (-ranks[t], t))[:16])
            require(set(np.flatnonzero(data["kept"][index])) == served, "Incorrect serving rank")
            for t, task in enumerate(order):
                end = clones.get(task, final)
                answer(task, final, data["parent"][index, t])
                answer(task, end, data["end"][index, t])
                answer(task, end if t in served else final, data["cap"][index, t])


def verify():
    """Read only public source metadata, the commitment and the sealed forecasts."""
    raw = predict.LOCK.read_bytes()
    lock = json.loads(raw)
    require(
        tasks.serialize(lock) == raw and lock["protocol"] == predict.checked(),
        "Different sealed protocol",
    )
    require(tuple(predict.learn.NAMES) == NAMES, "Unexpected policy order")
    require(set(lock["experiments"]) == {"qwen", "smol", "large"}, "Missing backbone")
    widths = {int(k): n for k, n in fresh.metadata()["counts"].items()}
    schedule = list(plan.runs())
    require(len(schedule) == 80, "Incomplete schedule")
    for model, source in lock["experiments"].items():
        audit = Verification()
        for k, (spec, digest) in enumerate(zip(schedule, source["hashes"], strict=True), 1):
            data = predict.unpack(predict.path(model, k))
            require(set(data) == FIELDS | {"stamp", "index"}, "Unexpected forecast fields")
            require(
                int(data["index"]) == k
                and data["stamp"].item() == source["stamp"]
                and seal.digest(data) == digest,
                f"Changed forecast {model} {k}",
            )
            try:
                audit.episode(data, spec, widths)
            except ValueError as error:
                raise ValueError(f"{model} run {k} failed on {error}") from error
        print(
            model,
            "verified",
            len(schedule),
            "histories and",
            audit.repeats,
            "repeated observations",
            flush=True,
        )
    require(
        predict.LOCK.read_bytes() == raw and predict.checked() == lock["protocol"],
        "The commitment or protocol changed during verification",
    )
    print("Verified commitment SHA-256", sha256(raw).hexdigest())


def self_test():
    """Exercise both resolutions of a provisional share and a final unresolved offer."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_probation import Toy
    from prospect import stream
    from prospect.edit import Views

    class ShareVote(Toy):
        def choose(self, u, counts):
            return SHARE

    voter = ShareVote()
    rng = np.random.default_rng(704)
    widths = {k: 18 if k == 7 else 32 for k in plan.STUDY}
    query = {
        k: Views(rng.normal(size=(2, n, 12)), rng.normal(size=(2, n))) for k, n in widths.items()
    }
    signs = np.array([1.0, -1.0] * 24)
    x, y = {}, {}
    audit = Verification()
    for spec in list(plan.runs())[:2]:
        fold, seed, flip, panel, order = spec
        for t, task in enumerate(order):
            # The first edit helps the next task. The sixth leaves a tie.
            # The last edit cannot be promoted because no next task arrives.
            axis = {0: 0, 1: 0, 5: 1, 43: 2}.get(t, 3)
            a = np.zeros((2, 48, 12))
            a[0, :, axis], a[1, :, axis] = signs, -signs
            score = 2 * a[:, :, axis] if axis == 3 else np.zeros((2, 48))
            x[task] = Views(a, score)
            y[task] = (signs > 0).astype(np.uint8)
        base = stream.play(
            "checked", x, y, order, predict.predict.sample(fold, seed), flip, 5.0, voter, fold, seed
        )
        reference = np.asarray([r.row() for r in base.records])
        data = predict.episode(spec, x, y, query, 5.0, 0.5, voter, reference)
        audit.episode(data, spec, widths)
        w, p, f = [NAMES.index(t) for t in ("wait", "probation", "fork")]
        require(
            data["paths"][p, [0, 5, 43], 1].tolist() == [SHARE] * 3
            and data["paths"][p, [0, 5, 43], 10].tolist() == [SHARE, FORK, FORK],
            "Synthetic fixture did not create the required cases",
        )
        for field, idx, value in (
            ("paths", (w, 0, 0), KEEP),
            ("paths", (w, 43, 10), SHARE),
            ("paths", (p, 0, 11), -1),
            ("paths", (p, 5, 11), 0),
            ("shadows", (0, 0, 0, 0), None),
            ("first", (w, 1, 0), None),
            ("parent", (f, 0, 0), None),
            ("end", (w, 43, 0), None),
            ("cap", (f, 0, 0), None),
            ("kept", (f, 0), None),
        ):
            changed = data[field].copy()
            changed[idx] = int(changed[idx]) ^ 1 if value is None else value
            try:
                Verification().episode({**data, field: changed}, spec, widths)
            except ValueError:
                continue
            raise AssertionError(f"Accepted corrupt synthetic {field} at {idx}")
    print("Synthetic checks passed for both orientations and 20 corrupted records")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true", help="Generated CPU examples only")
    args = cli.parse_args()
    os.chdir(ROOT)
    if args.self_test:
        self_test()
    else:
        verify()
