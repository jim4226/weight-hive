"""Second implementation of the live contrasts and exact selection calculation.

Independent code path from compressed decision and score tables. Does not import
the experimental pipeline. This checks accounting and pairing, not inference.
"""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import gzip
import hashlib
import json
import math

import numpy as np


ARMS = ("original", "exposed", "random")
EFFECTS = ("protection", "gain", "final", "net", "swap_net")
MEMBERS = 37
HISTORIES = 296
DEN = HISTORIES * 30 * 48
EXCLUDED = {"epistemic_reasoning", "question_selection", "timedial"}


def check(value, ref, context):
    if not math.isclose(value, ref, rel_tol=0, abs_tol=5.01e-7):
        raise ValueError(f"{context} got {value} instead of {ref}")


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


def task_ids(fold, seed):
    def priority(i):
        key = f'["wh-affected-1","order",{fold},{seed},{i}]\n'
        return hashlib.sha256(key.encode("ascii")).digest()

    unseen = {(fold + j) % MEMBERS for j in range(7)}
    return sorted(set(range(MEMBERS)) - unseen, key=priority)


def timing(decisions, scored):
    ids = [decision[1] for decision in decisions]
    total = Counter()
    data = []
    for action, score in zip(ids, scored["tasks"], strict=True):
        start, change, previous, other, _, _, last, base, flip, alt = score
        after = start if action == 0 else change
        total["arrival"] += start - base
        total["immediate"] += after - start
        total["late"] += last - after
        total["net"] += last - base
        if action == 1:
            total["earlier"] += previous
            total["unseen"] += other
        data.append([last - after, after - start, last, last - base, flip - alt])
    if total["earlier"] != total["late"]:
        raise ValueError("Sum of propagated effects does not equal the later change")
    if total["unseen"] != sum(scored["panel"][-1]) - sum(scored["panel"][0]):
        raise ValueError("Panel changed without a corresponding shared write")
    if total["arrival"] + total["immediate"] + total["late"] != total["net"]:
        raise ValueError("Ledger does not sum")
    return data, total


def selection(decisions, shadow, scores, cells):
    """Recover m times population covariance with exact rational arithmetic."""
    n = k = 0
    sx = Counter()
    joint = Counter()
    for r, alt, z in zip(decisions, shadow, scores, strict=True):
        if r[0] == 1 and r[7] > r[6] and n:
            shared = int(alt[1] >= alt[0])
            bucket = cells[str(r[1]) + str(shared)]
            bucket["n"] += 1
            bucket["negative"] += int(z[2] < 0)
            for name, x in (("old", z[2]), ("new", z[1] - z[0]), ("panel", z[3])):
                sx[name] += x
                joint[name] += shared * x
                bucket[name] += x
            k += shared
            sx["eligible"] += 1
        n += int(r[1] != 2)
    p = Fraction(k, sx["eligible"]) if sx["eligible"] else 0
    return {name: joint[name] - p * sx[name] for name in ("old", "new", "panel")}


def verify_one(folder, name, reference, task_names, draws):
    logs = read(folder / f"{name}-decisions.json.gz")
    scores = read(folder / f"{name}-counts.json.gz")
    if len(logs) != HISTORIES or len(scores) != HISTORIES:
        raise ValueError("Unexpected history count")
    ledger = {arm: Counter() for arm in ARMS}
    by_key = np.zeros((3, MEMBERS, 5), dtype=int)
    covered = np.zeros(MEMBERS, dtype=int)
    vals = np.zeros((HISTORIES, 3, 5), dtype=int)
    cells = {label: Counter() for label in ("00", "01", "10", "11")}
    advantage = Counter()
    for h, (log, block) in enumerate(zip(logs, scores, strict=True)):
        tasks = task_ids(h // 8, h // 2 % 4)
        covered[tasks] += 1
        for ix, arm in enumerate(ARMS):
            data, c = timing(log["rows"][ix], block[ix])
            ledger[arm].update(c)
            by_key[ix, tasks] += data
            vals[h, ix] = np.sum(data, axis=0)
        advantage.update(selection(log["rows"][0], log["shadows"], block[0]["tasks"], cells))
    if not np.all(covered == 240):
        raise ValueError("Imbalanced task coverage")
    report = {}
    for arm, c in ledger.items():
        r = reference["arms"][arm]
        row = {key: c[key] * 100 / DEN for key in ("arrival", "immediate", "late", "net")}
        if abs(row["arrival"] - (r["before"] - r["base"])) > 1.001e-6:
            raise ValueError("Prior transfer changed")
        check(row["immediate"], r["gain"], arm)
        check(row["late"], -r["loss"], arm)
        check(row["net"], r["net"], arm)
        report[arm] = {k: round(v, 5) for k, v in row.items()}
    for pair, c in cells.items():
        for x, expected in reference["discord"][pair].items():
            check(c[x], expected, pair + x)
    table = reference["fixed"]
    ex, random = table["exposed"], table["count_matched"]
    check(ex["shares"], random["shares"], "fixed shares")
    for key, col, scale in (("old", "earlier_loss", -1), ("new", "gain", 1),
                            ("panel", "panel_per_edit", 1/7)):
        value = float(advantage[key] * 100 / DEN)
        # Each recorded mean is separately rounded to six decimals.
        if abs(scale * value - (ex[col] - random[col])) > 1.001e-6:
            raise ValueError(f"Mismatch in exact same-count comparison, {key}")
        report["exact_" + key] = round(value, 6)
    retain = [n for n, task in enumerate(task_names) if task not in EXCLUDED]
    for a, b in ((1, 0), (1, 2), (0, 2)):
        refs = reference["paired"][ARMS[a] + "-" + ARMS[b]]
        diff = vals[:, a] - vals[:, b]
        families = by_key[a] - by_key[b]
        for ix, label in enumerate(EFFECTS):
            # Explicitly gather each resampled history. No matrix of bootstrap weights.
            v = diff[:, ix].reshape(MEMBERS, 4, 2).sum(axis=2)
            samples = v[np.arange(MEMBERS)[None, :, None], draws].sum(axis=(1, 2)) * (100 / DEN)
            estimates = [v.sum() * (100 / DEN), *np.percentile(samples, (2.5, 97.5))]
            ref = refs[label]
            for observed, expected in zip(estimates, ref["paired"], strict=True):
                check(observed, expected, label)
            for j in (0, 1):
                check(diff[j::2, ix].sum() * 200 / DEN, ref["mappings"][j], "mapping")
            check(families[retain, ix].mean() * 100 / (240 * 48), ref["omit_three"], "omission")
            if "family_signs" in ref:
                counts = Counter(np.sign(families[:, ix]))
                if [counts[i] for i in (1, 0, -1)] != ref["family_signs"]:
                    raise ValueError("Task contrast reversed")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repository", type=Path)
    folder = p.parse_args().repository / "results" / "replaycheck"
    models = read(folder / "summary.json")["models"]
    names = [t["name"] for t in read(folder / "tasks.json")["tasks"]]
    rng = np.random.default_rng(722901)
    draws = rng.integers(0, 4, (10000, MEMBERS, 4))
    for m in ("large", "qwen", "smol"):
        print(m, json.dumps(verify_one(folder, m, models[m], names, draws), sort_keys=True))


if __name__ == "__main__":
    main()
