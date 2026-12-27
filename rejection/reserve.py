"""Test the three fixed alternatives on all remaining normalized messages."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

from direct.core import load_rows, normalized, unit
from direct.run import configuration
from routing.collect import router, require_frozen, save_or_check
from choice.split import sample
from .split import locked, manifest
from .policy import classify, STRENGTHS, PRIOR
from .ridge import train
from .study import fit, seal, read_vectors, targets, collect, fingerprint, result, make_table, csv_out

LOCK = Path(__file__).with_name("reserve.json")
N = 2327


def new_rows(root):
    prior = locked(root)
    names, table, menu = sample(root)
    seen = {normalized(q) for rows in table for _, q, _ in rows}
    seen.update(normalized(q) for g in load_rows(root, "test").values() for _, q in g)
    seen.update(normalized(q) for rows in [*prior.values(), menu] for _, q, _ in rows)
    ids = {name: i for i, name in enumerate(names)}
    pool = []
    for k, g in sorted(load_rows(root, "train").items()):
        for i, q in g:
            key = normalized(q)
            if key and key not in seen:
                seen.add(key)
                if k in ids:
                    pool.append((i, q, ids[k]))
    if len(pool) != N:
        raise ValueError("Reserve changed")
    return [pool[i] for i in np.random.default_rng(402725).permutation(len(pool))]


def comparison(first, weights, counts, dev, truth):
    offsets = [-a * counts / (PRIOR + counts) for a in STRENGTHS]
    pred = {f"s{j}": classify(dev, first, b) for j, b in enumerate(offsets)}
    chosen = int(np.argmax([int((x == truth).sum()) for x in pred.values()]))
    params = dict(
        frozen=(first, 0.0),
        quarter=(weights[5], 0.0),
        full=(weights[7], 0.0),
        scalar=(first, offsets[chosen]),
    )
    return params, chosen, pred


def freeze(p, base, earlier):
    _, _, idx, old = fit(base, earlier["train"], earlier["dev"], p.oncall, p.routing)
    if seal(p.routing, p.oncall, p.device, old, idx) != json.loads(
        (p.original / "fit.json").read_bytes()
    ):
        raise ValueError("Changed original fit")
    w = old["ridge"][0]
    x = unit(read_vectors(p.oncall, "first.npz", "first")[0] - base.center)
    d = unit(read_vectors(p.routing, "routing.npz", "digest")[0] - base.center)
    y = targets(earlier["train"])
    t = targets(earlier["dev"])
    states, issued, _, index = train(w, x, y, d, t)
    if index != 5 or STRENGTHS[5] != 0.25 or STRENGTHS[7] != 1.0:
        raise ValueError("Earlier development choice changed")
    a = issued["s5"]
    count = np.bincount(a[a != y], minlength=len(w))
    return comparison(w, states, count, d, t)


def stats(m):
    a, b = m["fixed"], m["broken"]
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / (2**n))


def run(p, pace):
    if p.out is not None and p.out.exists():
        raise FileExistsError("Choose a new folder")
    require_frozen(p.routing, p.direct)
    if json.loads((p.direct / "environment.json").read_bytes()) != configuration(p.device):
        raise ValueError("Incorrect model settings")
    earlier = locked(p.assets)
    rows = new_rows(p.assets)
    if json.loads(LOCK.read_bytes()) != manifest({"reserve": rows}):
        raise ValueError("Changed reserve")
    base = router(p.routing)
    params, index, dev = freeze(p, base, earlier)
    if p.out is not None and not (p.cache / "fit.json").exists():
        raise ValueError("Record new features first")
    p.cache.mkdir(parents=True, exist_ok=True)
    code = hashlib.sha256()
    for f in ("reserve.py", "ridge.py"):
        code.update(Path(__file__).with_name(f).read_text(encoding="utf8").encode("utf8"))
    fitdata = dict(
        fit=fingerprint(params),
        code=code.hexdigest(),
        scalar_index=index,
        ids=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
    )
    save_or_check(p.cache / "fit.json", fitdata)
    v = collect(p.assets, p.cache, p.device, pace, [q for _, q, _ in rows], p.out is not None)
    if p.out is None:
        return
    x = unit(v - base.center)
    predictions = {k: classify(x, *value) for k, value in params.items()}
    if fingerprint(params) != fitdata["fit"]:
        raise ValueError("Scorer mutated")
    truth = targets(rows)
    scores = {k: result(v, predictions["frozen"], truth) for k, v in predictions.items()}
    q = scores["quarter"]
    passed = q["correct"] >= scores["frozen"]["correct"] + 24 and q["correct"] > max(
        scores[k]["correct"] for k in ("scalar", "full")
    )
    final = dict(cases=N, scalar_index=index, test=scores, paired=stats(q), passed=passed)
    p.out.mkdir(parents=True)
    csv_out(p.out / "test.csv", make_table(rows, predictions))
    csv_out(p.out / "dev.csv", make_table(earlier["dev"], dev))
    (p.out / "summary.json").write_bytes(
        (json.dumps(final, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    print(json.dumps(final))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("lock", "record", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    for k in ("direct", "routing", "oncall", "original", "cache"):
        name = {"original": "rejection", "cache": "reserve"}.get(k, k)
        cli.add_argument("--" + k, type=Path, default=Path("cache") / name)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if not 0 <= a.pause <= 120 or ((a.mode == "score") != (a.out is not None)):
        cli.error("Supply --out for scoring only. Pause range is 0 through 120.")
    if a.mode == "lock":
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            json.dump(manifest({"reserve": new_rows(a.assets)}), f, indent=2)
            f.write("\n")
    else:
        run(a, lambda: time.sleep(a.pause))
