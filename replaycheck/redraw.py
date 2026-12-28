"""Exact, conditional rereads of the held-out practice audit. See REDRAW.md.

No model features or individual example labels are needed for this calculation.
"""

from collections import Counter
from functools import lru_cache
import argparse
import gzip
import json
from math import comb, fsum
from pathlib import Path

from . import design as d, verify


@lru_cache(maxsize=65536)
def ways(total, better, worse, draws):
    """Counts of unordered subsets by signed change in correct answers."""
    zero = total - better - worse
    if min(better, worse, zero, draws) < 0 or draws > total:
        raise ValueError("Impossible population")
    ans = Counter()
    for win in range(min(draws, better) + 1):
        for loss in range(min(draws - win, worse) + 1):
            k = draws - win - loss
            if k <= zero:
                ans[win - loss] += comb(better, win) * comb(worse, loss) * comb(zero, k)
    return tuple(sorted(ans.items()))


def probability(distribution, denominator):
    if sum(n for _, n in distribution) != denominator or denominator <= 0:
        raise ValueError("Sample space mismatch")
    return sum(n for z, n in distribution if z >= 0) / denominator


def uniform(total, better, worse, draws):
    return probability(ways(total, better, worse, draws), comb(total, draws))


def spread(groups, width=16, draws=16):
    """Count score changes over all allocations with q or q+1 draws per key."""
    e = len(groups)
    if e < 1 or not 0 <= draws <= e * width:
        raise ValueError("Bad allocation")
    q, r = divmod(draws, e)
    states = {(0, 0): 1}
    for i, (nplus, nminus) in enumerate(groups):
        new = Counter()
        for (extras, score), nways in states.items():
            for add in (0, 1):
                k = extras + add
                if k > r or k + (e - i - 1) < r:
                    continue
                for delta, count in ways(width, nplus, nminus, q + add):
                    new[k, score + delta] += nways * count
        states = new
    total = comb(e, r) * comb(width, q) ** (e - r) * comb(width, q + 1) ** r
    return probability([(z, n) for (k, z), n in states.items() if k == r], total)


def path(model, root):
    return root / f"{model}-practice.json.gz"


def events(model, root):
    pack = json.loads(gzip.decompress(path(model, root).read_bytes()))
    if pack["seal"] != d.digest(d.OUT / "commitment.json") or pack["model"] != model:
        raise ValueError("Mismatched practice record")
    events = pack["events"]
    if [(h, t) for h, t, _ in events] != sorted({(h, t) for h, t, _ in events}):
        raise ValueError("Unordered or duplicate events")
    return {(h, t): rows for h, t, rows in events}


def row(groups, past, a, b):
    if not groups or past < len(groups) or any(
        len(g) != 2 or any(type(x) is not int or x < 0 for x in g) or sum(g) > 16
        for g in groups
    ):
        raise ValueError("Malformed practice record")
    wins = sum(pair[0] for pair in groups)
    misses = sum(pair[1] for pair in groups)
    return {
        "actual_original": int(a),
        "actual_exposed": int(b),
        "fresh_original": uniform(16 * past, wins, misses, 16),
        "fresh_omit": uniform(16 * len(groups), wins, misses, 16),
        "fresh_exposed": spread(groups),
        "all_exposed_rows": int(wins >= misses),
    }


def summarize(items):
    if not items:
        raise ValueError("No eligible shares")
    results = {}
    for method in items[0][0]:
        n = fsum(p[method] for p, _, _, _ in items)
        harm = fsum(p[method] for p, z, _, _ in items if z[2] < 0)
        old = fsum(p[method] * z[2] for p, z, _, _ in items)
        new = fsum(p[method] * (z[1] - z[0]) for p, z, _, _ in items)
        results[method] = {
            "allowed": round(n, 6),
            "harmful": round(harm, 6),
            "harm_rate": round(harm / n, 6) if n else None,
            "loss_pp": round(-100 * old / (296 * 30 * 48), 6),
            "gain_pp": round(100 * new / (296 * 30 * 48), 6),
        }
    out = {}
    for tag in ("actual_original", "actual_exposed"):
        damage = [p for p, z, _, _ in items if p[tag] and z[2] < 0]
        out[tag] = {
            "harmful": len(damage),
            "still_allowed": sum(p["all_exposed_rows"] for p in damage),
        }
    return {
        "n": len(items),
        "mean_full_cost": round(fsum(16 * e for _, _, e, _ in items) / len(items), 6),
        "full_max": max(16 * e for _, _, e, _ in items),
        "full_strict": sum(margin > 0 for _, _, _, margin in items),
        "full_strict_harm": sum(margin > 0 and z[2] < 0 for _, z, _, margin in items),
        "comparisons": results,
        "harm_overlap": out,
    }


def compute(root):
    records = {m: events(m, root) for m in d.MODELS}
    rows = {m: [] for m in d.MODELS}
    for k, _, m, log, counts, info in verify.audited():
        for t, (r, z, extra) in enumerate(zip(
            log["rows"][0], counts[0]["tasks"], info[0], strict=True
        )):
            e, votes, _, _ = extra
            if e and r[0] == d.SHARE and r[7] > r[6]:
                groups = records[m].pop((k, t))
                if len(groups) != e:
                    raise ValueError("Missing practice keys")
                probs = row(groups, t, votes[0], votes[1])
                rows[m].append((probs, z, e, sum(x - y for x, y in groups)))
    if any(records.values()):
        raise ValueError("Unexpected practice proposals")
    return {m: summarize(seq) for m, seq in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.OUT, help="directory of practice tallies")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target = args.root / "redraw.json"
    results = compute(args.root)
    if args.write:
        with target.open("xb") as f:
            f.write(d.data(results))
    if target.read_bytes() != d.data(results):
        raise ValueError("Conditional check differs")
    print("Conditional redraws verified", [(m, z["n"]) for m, z in results.items()])


if __name__ == "__main__":
    main()
