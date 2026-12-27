"""Freeze and score a two-sided weight update against two conditional specialists."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from direct.run import atomic_npz
from hive.intent_data import digest, REVISION
from scope.capture import load
from scope.data import checked
from scope.study import write_new
from . import context_core as core
from . import context_metric as metric
from . import context_route as route
from . import context_samples as samples
from . import curvature as curve
from . import prose, refinement as ref, retention as old

CODE = (
    "context.md",
    "context_samples.py",
    "context_core.py",
    "context_metric.py",
    "context_route.py",
    "context_reader.py",
    "context_study.py",
    "context_physical.py",
    "curvature.py",
    "prose.py",
    "retention.py",
    "refinement.py",
    "protection.py",
)
ROOT = Path(__file__).resolve().parent
DEST = Path("cache/context")
LOCK = Path("results/context/lock.json")
REF = Path("results/speech")
N_LIVE = 128


def upstream(assets=Path("assets")):
    return SimpleNamespace(
        root=Path("cache/minds"),
        cache=Path("cache/speech"),
        old_cache=Path("cache/scope"),
        old_lock=Path("results/scope/selection.json"),
        assets=assets,
        lock=REF / "lock.json",
        record=REF / "order.json",
        state=Path("cache/refinement/state.npz"),
        choice=REF / "refinement_lock.json",
        scores=REF / "refinement.json",
        evidence=REF / "curvature.json",
    )


def recipe(folder):
    a = upstream()
    return dict(
        revision=REVISION,
        files={k: sha256((ROOT / k).read_text(encoding="utf8").encode()).hexdigest() for k in CODE},
        prior=dict(
            **old.hashes(a),
            choice=digest(a.choice),
            scores=digest(a.scores),
            curvature=digest(a.evidence),
            live=digest(REF / "prose.json"),
        ),
        calibration=digest(folder / "calibration.json"),
        calibration_raw=digest(folder / "calibration.npz"),
        state=digest(folder / "fitted.npz"),
    )


def check_freeze(path, folder):
    record = json.loads(path.read_bytes())
    if record["recipe"] != recipe(folder) or record["primary"] != "both":
        raise ValueError("Context calibration, code, evidence or state changed")
    return record


def corpus(folder, split, plan=None):
    path = folder / (split + ".npz")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    n = prose.N if split == "calibration" else samples.TEST_N
    expected = dict(
        archive=digest(path),
        plan=plan,
        rows=n,
        split=split,
        validation=prose.ARCHIVE_SHA,
        code=digest(ROOT / "context_samples.py"),
        test=None if split == "calibration" else samples.TEST_SHA,
        revision=REVISION,
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected language features or split")
    with np.load(path, allow_pickle=False) as f:
        r, z, y = f["r"], f["z"], f["target"]
    if (
        r.shape != (n, 896)
        or z.shape != (n, 4864)
        or y.shape != (n,)
        or not all(np.isfinite(v).all() for v in (r, z, y))
        or y.dtype.kind not in "iu"
    ):
        raise ValueError("Unexpected language feature dimensions")
    return (r, z), y


def restore(folder, lock):
    check_freeze(lock, folder)
    with np.load(folder / "fitted.npz", allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def right_hand(coord, z, guard, matrix):
    """From the banking coordinates into physical projection columns."""
    v = coord.direction
    t = matrix - np.outer(v, v @ matrix)
    x = np.asarray(z[:, coord.slots], float) / coord.factors
    g = np.asarray(guard[:, coord.slots], float) / coord.factors
    u, stats = core.protect_inputs(x, g, t)

    def physical(term):
        result = np.empty_like(term)
        result[coord.slots] = term / coord.factors[:, None]
        return result

    return physical(t), physical(u), stats


def changes(state, raw, service):
    """Return low-rank effects and explicit call masks, never labels."""
    r, z = raw
    if service not in ("banking", "prose", "reader", "assistant"):
        raise ValueError("Unknown comparison service")
    cut = float(state["cutoff"])
    if not np.isfinite(cut):
        raise ValueError("Nonfinite cutoff")
    fire = route.score(state, raw) >= cut
    off = np.zeros(len(r), bool)
    oracle = np.full(len(r), service == "banking", bool)
    earlier, mixed = state["earlier"], state["mixed"]
    a, b = z @ state["old_right"], z @ state["new_right"]
    return {
        "earlier": (a, earlier, off),
        "mixed": (a, mixed, off),
        "both": (b, mixed, off),
        "call": (a * fire[:, None], earlier, fire),
        "combined": (b * fire[:, None], mixed, fire),
        "ideal": (a * oracle[:, None], earlier, oracle),
    }


def language(state, raw, truth, vocab, eps):
    updates = changes(state, raw, "prose")
    terms = {k: (s, lift) for k, (s, lift, _) in updates.items()}
    out = metric.evaluate(raw[0], terms, vocab, eps, truth)
    return core.language_summary(out, truth, {k: v[2] for k, v in updates.items()})


def bank(state, raw, rows, head, coords, ids):
    truth = np.array([r.label for r in rows])
    groups = np.array([ids[r.source] for r in rows])
    logits = head(coords.encode(*raw)[0])
    response = head.w / coords.scale[:, None]
    predictions = {"original": logits.argmax(axis=1)}
    counts = {"original": 0}
    for k, (s, left, mask) in changes(state, raw, "banking").items():
        predictions[k] = (logits + s @ (left.T @ response)).argmax(axis=1)
        counts[k] = int(mask.sum())
    ref_ok = (predictions["earlier"] == truth).astype(int)
    differences = {k: (guess == truth).astype(int) - ref_ok for k, guess in predictions.items()}
    return dict(
        rows=len(truth),
        groups=len(set(groups)),
        methods={
            k: dict(
                correct=int((y == truth).sum()),
                calls=counts[k],
                vs_earlier=old.change_counts(predictions["earlier"], y, truth),
            )
            for k, y in predictions.items()
        },
        intervals=core.intervals(differences, groups),
    )


def registered(state, case):
    r, z = case.old.raw
    methods = {}
    for k, (s, left, mask) in changes(state, (r, z), "assistant").items():
        outcome = case.impact(case.old, (r + s @ left.T, z))
        methods[k] = dict(
            calls=int(mask.sum()),
            pooled=outcome["pooled"]["changed"],
            routed=outcome["routed"]["changed"],
            routing=outcome["call_changes"],
            lookup=outcome["lookup_changes"],
        )
    return dict(rows=len(r), methods=methods)


def prepare(assets):
    a = upstream(assets)
    trial = SimpleNamespace(**vars(a))
    trial.record = a.choice
    choice = json.loads(a.choice.read_bytes())
    base = json.loads(a.evidence.read_bytes())
    if choice["basis"] != ref.basis(trial) or base["inputs"] != dict(
        **old.hashes(a), choice=digest(a.choice), scores=digest(a.scores)
    ):
        raise ValueError("Different original study")
    return a, choice, base, ref.prepare(trial)


def freeze(args):
    folder = args.cache
    if any((folder / k).exists() for k in ("test.npz", "test.json", "fitted.npz", "lock.json")):
        raise FileExistsError("Use a fresh calibration directory")
    cal, truth = corpus(folder, "calibration")
    a, choice, base, prepared = prepare(args.assets)
    head, _, coords, fit, _, _, parts, ids = prepared
    _, items = checked(a.assets)
    assist = load(a.old_cache, "base", items["base"])
    print("Fitting the call rule and solving for the input constraints", flush=True)
    router = route.fit(fit, assist, cal)
    scores = route.score(router, load(a.old_cache, "tune", items["tune"]))
    threshold = route.threshold(scores)
    with np.load(a.state, allow_pickle=False) as params:
        right, other, stats = right_hand(coords[1], fit[1], cal[1], params["wide_all"])
    print("Estimating sensitivity on assistant and prose calibration rows", flush=True)
    vocab, eps = curve.language_head(a.assets)
    sel = np.random.default_rng(34012).choice(len(assist[0]), 512, replace=False)
    h = curve.fisher(assist[0][sel], vocab, eps)
    j = curve.fisher(cal[0], vocab, eps)
    # These readout matrices depend only on the previously fitted heads.
    basis = old.Testbed(a).constraints["registered"]
    first = curve.lifts(basis.fresh, basis.old, core.metric(h))["weighted"]
    second = curve.lifts(basis.fresh, basis.old, core.metric(h, j))["weighted"]
    ratios = {
        k: float(np.linalg.norm(lift @ g.T) / choice["projection_norm"])
        for k, lift, g in (
            ("earlier", first, right),
            ("mixed", second, right),
            ("both", second, other),
        )
    }
    if abs(ratios["earlier"] - base["policies"]["wide_all"]["weighted"]["relative_norm"]) > 1e-9:
        raise ValueError("Earlier physical update did not reproduce")
    state = dict(
        **router,
        cutoff=np.asarray(threshold),
        earlier=first,
        mixed=second,
        old_right=right,
        new_right=other,
    )
    print("Scoring calibration", flush=True)
    language_report = language(state, cal, truth, vocab, eps)
    del vocab
    rows = parts["tune"]
    banking = bank(state, load(a.cache, "tune", rows), rows, head, coords[0], ids)
    atomic_npz(folder / "fitted.npz", **state)
    report = dict(
        primary="both",
        recipe=recipe(folder),
        diagnostics=stats,
        relative_norm=ratios,
        rule=dict(
            positive=len(fit[0]),
            negative=len(assist[0]) + len(truth),
            cutoff=threshold,
            assistant_validation=len(scores),
            triggered=int((scores >= threshold).sum()),
        ),
        validation=banking,
        calibration=language_report,
    )
    write_new(folder / "lock.json", report)
    print("Freeze", digest(folder / "lock.json"), report["rule"], stats, flush=True)


def score(args):
    from . import context_reader

    out = args.output
    if out.exists():
        raise FileExistsError("Choose a fresh report path")
    folder = args.cache
    state = restore(folder, args.lock)
    raw, truth = corpus(folder, "test", digest(args.lock))
    a, _, _, prepared = prepare(args.assets)
    head, _, coords, _, _, _, parts, ids = prepared
    print("Scoring new text", flush=True)
    vocab, eps = curve.language_head(a.assets)
    lang = language(state, raw, truth, vocab, eps)
    del vocab
    case = old.Testbed(a)
    banking = bank(state, case.new.raw, parts["hold"], head, coords[0], ids)
    assistant = registered(state, case)
    print("Measuring interference on the reader service", flush=True)
    reader = context_reader.evaluate(lambda raw: changes(state, raw, "reader"))
    report = dict(
        lock=digest(args.lock),
        sample=json.loads((folder / "test.json").read_bytes()),
        language=lang,
        banking=banking,
        assistant=assistant,
        reader=reader,
        outcomes=core.goals(lang, banking, assistant),
        draws=core.DRAWS,
        seed=core.SEED,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    write_new(out, report)
    print("Outcomes", report["outcomes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("--cache", type=Path, default=DEST)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--output", type=Path, default=Path("runs/context/summary.json"))
    opts = p.parse_args()
    (freeze if opts.stage == "freeze" else score)(opts)
