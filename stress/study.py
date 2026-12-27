"""CPU replay of the original streams with missing or flipped feedback."""

from collections import defaultdict
import csv
from itertools import product
from types import SimpleNamespace

import numpy as np

from hive.compare import ACTIVE
from hive.evaluate import support_indices
from hive.heads import Heads
from hive.intent_data import SEEDS, examples
from hive.menus import menus
from hive.online import BLOCK, Parent
from hive.online_data import read_cache
from replication.data import N, tasks
from replication.record import read

MASKS = (101, 203, 307, 409, 503, 607, 701, 809)
GRID = tuple(product((1 / 8, 1 / 2, 1.0), (0.0, 0.10, 0.25, 0.50)))
CASES = (
    ("frozen", None, None),
    ("trust", None, None),
    *(("feedback", cov, flip) for cov, flip in GRID),
)


def inputs(corpus, root, cache):
    """Load signed-off caches without invoking an encoder or generating examples."""
    if corpus == "clinc":
        for j, names in enumerate(menus(root), 1):
            decoder, gamma, anchors, x, test, _, _ = read_cache(cache / f"menu-{j}", names)
            parent = Parent.create(decoder, gamma, anchors)
            y = np.array(examples(root, "train", names)[1])
            truth = np.array(examples(root, "test", names)[1])
            draws = {s: support_indices(s, len(y), N) for s in SEEDS}
            yield names, parent.prototypes, parent.embed(x), y, draws, parent.embed(test), truth
    elif corpus == "massive":
        for j, task in enumerate(tasks(root), 1):
            a, _ = read(cache / f"menu-{j}", task)
            y = np.array([task.train[i].target for i in task.used])
            truth = np.array([item.target for item in task.test])
            draws = {s: np.searchsorted(task.used, task.draws[s]) for s in SEEDS}
            yield task.labels, a["initial"], a["train"], y, draws, a["test"], truth
    else:
        raise ValueError("Expected clinc or massive")


def uniforms(corpus, menu, seed):
    code = {"clinc": 1, "massive": 2}[corpus]
    return [np.random.default_rng([m, code, menu, seed]).random((N, 2)) for m in MASKS]


def adapt(names, initial, train, targets, case, draws):
    """Expose only boolean approvals to the head after all guesses in a block."""
    if len(train) != N or targets.shape != (N,) or not np.all((0 <= targets) & (targets < ACTIVE)):
        raise ValueError("Expected the original 384 active training rows")
    method, coverage, flip = case
    bank = Heads(SimpleNamespace(prototypes=initial), guard=True, labels=names)
    counts = np.zeros(4, dtype=np.int64)
    for start in range(0, N, BLOCK):
        b = slice(start, start + BLOCK)
        issued = bank.begin(train[b])
        if method == "frozen":
            bank.discard()
            continue
        correct = issued == targets[b]
        if method == "trust":
            visible = np.zeros(BLOCK, dtype=bool)
            approved = np.ones(BLOCK, dtype=bool)
        elif method == "feedback":
            visible = draws[b, 0] < coverage
            approved = visible & (correct ^ (draws[b, 1] < flip))
        else:
            raise ValueError(method)
        bank.finish(approved)
        active = issued < ACTIVE
        written = active & approved
        counts += [
            visible.sum(),
            written.sum(),
            (visible & active & ~correct).sum(),
            (written & ~correct).sum(),
        ]
    return bank, counts


def references(path):
    """Read only the original 384-request predictions for the three checks."""
    rows = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as fp:
        for r in csv.DictReader(fp):
            if int(r.get("support", N)) == N:
                rows[int(r["menu"]), int(r["seed"])].append(
                    [int(r[k]) for k in ("row", "target", "frozen", "trust", "confirmed")]
                )
    return {k: np.array(v) for k, v in rows.items()}


def replay(corpus, menus_data, reference):
    """Rows of hit counts are indexed by menu, policy, mask seed and class."""
    hits, totals, events = [], [], []
    for menu, (names, initial, x, y, ids, query, truth) in enumerate(menus_data, 1):
        shape = (len(CASES), len(MASKS))
        scores = np.zeros((*shape, 20), dtype=np.int64)
        counts = np.zeros((*shape, 4), dtype=np.int64)
        for seed in SEEDS:
            idx = ids[seed]
            train, targets = x[idx], y[idx]
            sample = uniforms(corpus, menu, seed)
            old = reference.pop((menu, seed))
            if not np.array_equal(old[:, 0], np.arange(len(truth))) or not np.array_equal(
                old[:, 1], truth
            ):
                raise ValueError("Reference test rows differ")
            blocked = old[:, 2] >= ACTIVE
            for i, case in enumerate(CASES):
                fixed = i < 2 or case[1:] == (1.0, 0.0)
                for k in [0] if fixed else range(len(MASKS)):
                    bank, tally = adapt(names, initial, train, targets, case, sample[k])
                    pred = bank.predict(query)
                    if fixed and not np.array_equal(pred, old[:, i + 2 if i < 2 else 4]):
                        raise ValueError(f"Original {case} mismatch in menu {menu}, seed {seed}")
                    if not np.array_equal(pred[blocked], old[blocked, 2]):
                        raise ValueError("Protected prediction changed")
                    which = slice(None) if fixed else k
                    scores[i, which] += np.bincount(truth[pred == truth], minlength=20)
                    counts[i, which] += tally
        hits.append(scores)
        totals.append(np.bincount(truth, minlength=20) * len(SEEDS))
        events.append(counts)
        print(f"{corpus} menu {menu} complete. All three reference checks passed.", flush=True)
    if reference or len(hits) != {"clinc": 5, "massive": 3}[corpus]:
        raise ValueError("Reference or cache has unexpected menus")
    return np.stack(hits), np.stack(totals), np.stack(events)


def measure(hit, totals):
    """Per-mask macro, micro and protected accuracy after pooling support draws."""
    active = totals[:, :ACTIVE]
    correct = hit[:, :, :ACTIVE].transpose(1, 0, 2)
    valid = active > 0
    macro = (correct[:, valid] / active[valid]).mean(1)
    micro = correct.sum((1, 2)) / active.sum()
    protected = hit[:, :, ACTIVE:].sum((0, 2)) / totals[:, ACTIVE:].sum()
    return macro, micro, protected


def table(hits, totals, events):
    """Report all grid cells. Overall flags compare with each fixed baseline."""
    rows, local = [], []
    for menu in [*range(1, len(hits) + 1), 0]:
        part = slice(menu - 1, menu) if menu else slice(None)
        macros = []
        for i, (method, coverage, flip) in enumerate(CASES):
            macro, micro, control = measure(hits[part, i], totals[part])
            macros.append(macro.mean())
            seen, kept, errors, bad = events[part, i].sum((0, 1))
            streams = len(hits[part]) * len(SEEDS) * len(MASKS)
            rows.append(
                dict(
                    menu=menu or "all",
                    policy=method,
                    coverage=coverage,
                    flip=flip,
                    macro_pct=100 * macro.mean(),
                    micro_pct=100 * micro.mean(),
                    controls_pct=100 * control.mean(),
                    mask_low_pct=100 * macro.min(),
                    mask_high_pct=100 * macro.max(),
                    observed_pct=100 * seen / (N * streams),
                    writes=kept / streams,
                    false_approval_pct=100 * bad / errors if errors else None,
                    wrong_share_pct=100 * bad / kept if kept else None,
                    lead=None,
                    two_points=None,
                )
            )
        if menu:
            local.append(macros)
    overall = rows[-len(CASES) :]
    for i, row in enumerate(overall[2:], 2):
        rivals = overall[:2]
        better = [row[k] > base[k] + 1e-10 for k in ("macro_pct", "micro_pct") for base in rivals]
        wins = [(np.array(local)[:, i] > np.array(local)[:, j] + 1e-12).sum() for j in (0, 1)]
        margin = min(row["macro_pct"] - base["macro_pct"] for base in rivals)
        safe = row["controls_pct"] >= overall[0]["controls_pct"] - 2 - 1e-10
        row["lead"] = int(all(better))
        row["two_points"] = int(margin >= 2 - 1e-10 and min(wins) >= min(len(local), 4) and safe)
    return rows
