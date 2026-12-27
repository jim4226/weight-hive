"""Tune shared final-projection corrections, then test the frozen choices separately."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from hive.intent_data import MODEL_DIR, MODEL_FILES, digest
from scope.capture import load
from scope.edits import Coordinates, Head, finite_2d
from scope.physical import drift
from scope.study import write_new

from .speech_stats import DRAWS, SEED, paired
from .speech_study import STATE, inputs, validate

LOCK = "3a7f7f8adc87fcb52f689ebc47084a80007442570e6a7bb195efc14031bc395b"
GRID = (0.001, 0.005, 0.01, 0.05, 0.2, 1.0, 5.0)
PRIMARY = "wide_all"
EDITS = ("write", "narrow_late", "narrow_all", "wide_late", PRIMARY)
MODELS = (*EDITS[1:], "pool_z", "pool_xz")


def projection_norm(assets):
    """Read just the verified final weight tensor, unpacking bfloat16 exactly."""
    path = assets / MODEL_DIR / "model.safetensors"
    if digest(path) != MODEL_FILES[path.name]:
        raise ValueError("Different Qwen weights")
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        meta = header["model.layers.23.mlp.down_proj.weight"]
        if meta["dtype"] != "BF16" or meta["shape"] != [896, 4864]:
            raise ValueError("Unexpected final projection")
        start, end = meta["data_offsets"]
        f.seek(start, 1)
        bits = np.frombuffer(f.read(end - start), dtype="<u2")
    values = (bits.astype("<u4") << 16).view("<f4").astype(float)
    return float(np.linalg.norm(values))


def ridge_path(design, targets):
    """Reuse a label-independent Gram matrix and solve for several targets at once."""
    x, y = finite_2d(design), finite_2d(targets)
    if len(x) != len(y):
        raise ValueError("Unpaired targets")
    dual = x.shape[1] > len(x)
    gram = x @ x.T if dual else x.T @ x
    rhs = y if dual else x.T @ y
    for penalty in GRID:
        regularized = gram.copy()
        regularized.flat[:: len(gram) + 1] += penalty
        weights = np.linalg.solve(regularized, rhs)
        yield penalty, x.T @ weights if dual else weights


def choose(counts):
    return max(range(len(GRID)), key=lambda i: (counts[i], GRID[i]))


def joined(x, z):
    return np.hstack((x, z)) / np.sqrt(2)


def tune(head, original, train, valid, y, early, labels):
    x, narrow, wide = train
    xt, narrow_t, wide_t = valid
    base = head(xt)
    errors = y - head(x)
    late = errors.copy()
    late[early] = 0
    bias = y.mean(axis=0)
    grid = {k: [] for k in MODELS}
    state = {"bias": bias}

    def hits(scores):
        if scores.shape != base.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid validation scores")
        return int((scores.argmax(1) == labels).sum())

    controls = {"initial": hits(base), "write": hits(base + narrow_t @ original)}

    def sweep(design, held, targets):
        for penalty, block in ridge_path(design, np.hstack(list(targets.values()))):
            for k, w in zip(targets, np.hsplit(block, len(targets)), strict=True):
                scores = (base if k in EDITS else bias) + held @ w
                correct = hits(scores)
                if k == "narrow_late" and penalty == 0.05:
                    if not np.allclose(w, original, rtol=1e-9, atol=1e-10) or correct != controls["write"]:
                        raise ValueError("Original all-write proposal changed")
                if not grid[k] or correct >= max(grid[k]):
                    state[k] = w.copy()  # Ascending penalties favor stronger shrinkage on ties.
                grid[k].append(correct)

    sweep(narrow, narrow_t, dict(narrow_late=late, narrow_all=errors))
    sweep(wide, wide_t, dict(wide_late=late, wide_all=errors, pool_z=y - bias))
    sweep(joined(x, wide), joined(xt, wide_t), dict(pool_xz=y - bias))
    chosen = {k: dict(penalty=GRID[choose(v)], correct=max(v)) for k, v in grid.items()}
    return dict(penalties=GRID, correct=grid, controls=controls, chosen=chosen), state


def replay(head, coords, correction, raw, expected, denominator):
    """Rebuild the full physical matrix in original column order and apply it directly."""
    residual, z = raw
    patch = np.zeros((residual.shape[1], z.shape[1]), dtype="<f8")
    patch[:, coords.slots] = coords.raw_delta(head.w, correction)
    norm = float(np.linalg.norm(patch))
    if not 0 < norm < np.inf or not 0 < denominator < np.inf:
        raise ValueError("Invalid weight norm")
    rank = int(np.linalg.matrix_rank(patch, tol=norm * 1e-9))
    actual = head((residual + z @ patch.T - coords.center) / coords.scale)
    error = drift(expected, actual)
    different = int((expected.argmax(1) != actual.argmax(1)).sum())
    if rank >= head.w.shape[1] or error > 1e-9 or different:
        raise ValueError("Physical patch disagrees with direct scores")
    return dict(sha256=hashlib.sha256(patch).hexdigest(), norm=norm, relative_norm=norm / denominator,
                rank=rank, max_score_error=error, different=different)


def encode(coords, raw):
    x, narrow = coords[0].encode(*raw)
    return x, narrow, coords[1].encode(*raw)[1]


def predictions(head, original, coords, raw, query, state, denominator):
    x, narrow, wide = query
    base = head(x)
    guesses = {"initial": base.argmax(1)}
    physical = {}
    for key in EDITS:
        full = key.startswith("wide")
        w = original if key == "write" else state[key]
        scores = base + (wide if full else narrow) @ w
        physical[key] = replay(head, coords[int(full)], w, raw, scores, denominator)
        guesses[key] = scores.argmax(1)
    for key, design in (("pool_z", wide), ("pool_xz", joined(x, wide))):
        guesses[key] = finite_2d(state["bias"] + design @ state[key]).argmax(1)
    return guesses, physical


def basis(a):
    source = hashlib.sha256()
    for ext in (".py", ".md"):
        source.update(Path(__file__).with_suffix(ext).read_text(encoding="utf8").encode())
    return dict(lock=digest(a.lock), code=source.hexdigest(), state=digest(a.state))


def prepare(a):
    if digest(a.lock) != LOCK:
        raise ValueError("Need original speech lock")
    plan = validate(a.lock, a.cache)
    labels, codes, parts, ids, mask, narrow, raw = inputs(a.root, a.cache)
    if len(labels) != 14 or codes != plan["order"] or mask.sum() != plan["early"]:
        raise ValueError("Different speech split")
    wide = Coordinates.fit(raw[0][mask], raw[1][mask], width=4864)
    with np.load(a.cache / STATE, allow_pickle=False) as f:
        head, original = Head(f["head"], f["bias"]), f["updates"].sum(0)
    return head, original, (narrow, wide), raw, mask, codes, parts, ids


def freeze(a):
    if a.record.exists() or a.state.exists():
        raise FileExistsError("Choose new selection and state paths")
    head, original, coords, fit, early, _, parts, _ = prepare(a)
    norm = projection_norm(a.assets)
    rows = parts["tune"]
    raw = load(a.cache, "tune", rows)
    valid = encode(coords, raw)
    truth = np.array([r.label for r in rows])
    y = np.eye(14)[[r.label for r in parts["fit"]]]
    table, state = tune(head, original, encode(coords, fit), valid, y, early, truth)
    guesses, physical = predictions(head, original, coords, raw, valid, state, norm)
    for name in MODELS:
        if table["chosen"][name]["correct"] != int((guesses[name] == truth).sum()):
            raise ValueError("Selected validation predictions changed")
    atomic_npz(a.state, **state)
    record = dict(basis=basis(a), primary=PRIMARY, rows=len(rows), projection_norm=norm,
                  tuning=table, physical=physical)
    a.record.parent.mkdir(exist_ok=True, parents=True)
    write_new(a.record, record)
    print("Validation", table["controls"], table["chosen"])
    print("Selection", digest(a.record))


def score(a):
    if a.out.exists():
        raise FileExistsError("Choose a fresh score path")
    record = json.loads(a.record.read_bytes())
    if record["basis"] != basis(a) or record["primary"] != PRIMARY:
        raise ValueError("Changed selection inputs")
    head, original, coords, _, _, codes, parts, ids = prepare(a)
    norm = projection_norm(a.assets)
    prior = json.loads((a.lock.parent / "summary.json").read_bytes())
    oracle = json.loads((a.lock.parent / "enumeration.json").read_bytes())
    if (prior["lock"] != LOCK or prior["test_features"] != digest(a.cache / "hold.npz")
            or oracle["lock"] != LOCK or oracle["unrestricted"]["best_correct"] != 2353
            or norm != record["projection_norm"]):
        raise ValueError("Original archive changed")
    rows = parts["hold"]
    raw = load(a.cache, "hold", rows)
    with np.load(a.state, allow_pickle=False) as state:
        guesses, physical = predictions(head, original, coords, raw, encode(coords, raw), state, norm)
    for name, patch in physical.items():
        if patch["sha256"] != record["physical"][name]["sha256"]:
            raise ValueError("Different physical patch")
    truth = np.array([r.label for r in rows])
    groups = np.array([ids[r.source] for r in rows])
    regions = np.array([r.region for r in rows])
    correct = {k: int((v == truth).sum()) for k, v in guesses.items()}
    details = {}
    for i, code in enumerate(codes):
        keep = regions == i
        hits = {k: int((v[keep] == truth[keep]).sum()) for k, v in guesses.items()}
        if any(hits[k] != prior["by_locale"][code]["correct"][k] for k in ("initial", "write")):
            raise ValueError("Original control changed")
        details[code] = dict(rows=int(keep.sum()), correct=hits)
    pairs = {k: paired(guesses[PRIMARY], v, truth, groups) for k, v in guesses.items() if k != PRIMARY}
    margin = correct[PRIMARY] - oracle["unrestricted"]["best_correct"]
    result = dict(selection=digest(a.record), test_features=prior["test_features"], rows=len(rows),
                  group_count=len(np.unique(groups)), draws=DRAWS, seed=SEED, correct=correct,
                  physical=physical, by_locale=details, comparisons=pairs, above_ceiling=margin > 0,
                  minus_ceiling=margin, positive_vs_write=pairs["write"]["low"] > 0)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write_new(a.out, result)
    print("Correct", correct, "Difference from oracle", margin)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    for field, default in (
        ("assets", "assets"), ("root", "cache/minds"), ("cache", "cache/speech"),
        ("lock", "results/speech/lock.json"), ("state", "cache/refinement/state.npz"),
        ("record", "runs/speech/refinement_lock.json"), ("out", "runs/speech/refinement.json"),
    ):
        cli.add_argument("--" + field, type=Path, default=Path(default))
    args = cli.parse_args()
    (freeze if args.stage == "freeze" else score)(args)
