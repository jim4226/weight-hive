"""Fit on historical ratings, freeze a public record, then score a disjoint set of comments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from hive.intent_data import digest
from scope.study import write_new

from . import capture, data, history, model
from .outcomes import summarize

ROOT = Path(__file__).resolve().parent
STATE = "reader_state.npz"


def code():
    h = hashlib.sha256(capture.recipe().encode())
    for f in (
        "protocol.md",
        "methods.md",
        "history.md",
        "history.py",
        "certify.py",
        "model.py",
        "outcomes.py",
        "study.py",
        "physical.py",
        "../scope/edits.py",
        "../hive/live_check.py",
    ):
        h.update((ROOT / f).read_text(encoding="utf8").encode())
    return h.hexdigest()


def arrays(state, prefix):
    return {k[len(prefix) :]: state[k] for k in state if k.startswith(prefix)}


def merge(prefix, state):
    return {prefix + k: v for k, v in state.items()}


def split_record(parts):
    return {
        k: dict(
            texts=len(items),
            rows=sum(len(i.votes) for i in items),
            signature=data.fingerprint(items),
        )
        for k, items in parts.items()
    }


def check_permission(record):
    expected = model.authorize(
        record["base"]["selected"], record["write"]["selected"], record["split"]["tune"]["rows"]
    )
    if record["installed"] is not expected:
        raise ValueError("Inconsistent permission to install a global weight change")


def check_before_selection(cache):
    if (cache / "test").exists():
        raise ValueError("A test feature directory already exists. Use a new experiment.")


def verify_state(cache, record):
    check_permission(record)
    filepath = cache / STATE
    if digest(filepath) != record["parameters"]:
        raise ValueError("The fitted state differs from the frozen choices")
    with np.load(filepath, allow_pickle=False) as f:
        state = dict(f)
    for prefix in ("main_", "local_"):
        spec = arrays(state, prefix)
        if (
            spec["enabled"].dtype.kind != "b"
            or not np.array_equal(spec["bounds"], model.make_bounds(spec["bank"]))
            or int(spec["enabled"].sum()) != record[prefix[:-1]]["enabled"]
        ):
            raise ValueError("Bounds or enabled readers changed")
    if any(not np.isfinite(v).all() for v in state.values()):
        raise ValueError("Nonfinite fitted state")
    return state


def validate_lock(path, cache, parts):
    record = json.loads(path.read_bytes())
    if record["code"] != code() or record["split"] != split_record(parts):
        raise ValueError("Code or underlying data differs from the selection record")
    for split in capture.TRAIN:
        h = hashlib.sha256()
        for start, _ in capture.chunks(parts[split]):
            p, meta = capture.shard(cache, split, start)
            if digest(p) != json.loads(meta.read_bytes())["features"]:
                raise ValueError("Changed historical feature file")
            h.update(meta.read_bytes())
        if h.hexdigest() != record["features"][split]:
            raise ValueError("Training feature archive changed")
    return record, verify_state(cache, record)


def learn(sets, n, enc):
    """No test features, assignments, or labels enter any fit or selection."""
    if set(sets) != set(capture.TRAIN):
        raise ValueError("Expected only fit, feedback and tune")
    x, _, r = sets["fit"]
    y, z, f = sets["feedback"]
    t, tz, u = sets["tune"]
    report = {}
    head, report["base"] = model.choose_head(x, r.votes, t, u, "initial")
    now = model.classify(y, head)
    original = model.classify(t, head)
    patch, report["write"] = model.choose_update(z, f.votes, now, tz, original, u)
    accept = model.authorize(report["base"]["selected"], report["write"]["selected"], len(u))
    report["installed"] = accept
    print("Adopt proposed change", accept, flush=True)
    delta = enc.lift(head, patch)
    report["patch"] = dict(
        width=len(patch),
        rank=int(np.linalg.matrix_rank(patch)),
        frobenius=float(np.linalg.norm(delta)),
    )
    validation = original + tz @ patch if accept else original
    # Generate predictions for learning personal effects without using any of
    # the item's own ratings to fit its updated global classifier.
    xfit = (
        model.out_of_fold(z, f.votes, now, report["write"]["selected"]["penalty"])
        if accept
        else now
    )
    main, report["main"] = model.personalize(xfit, f, validation, u, n, "shared", common=True)
    hist, report["history"] = history.learn(xfit, f, validation, u, n, report["main"])
    if accept:
        local, report["local"] = model.personalize(now, f, original, u, n, "local")
    else:
        local = {k: v for k, v in main.items() if k != "common"}
        report["local"] = {k: v for k, v in report["main"].items() if k != "common"}
    # A stronger comparator can discard the earlier head and refit all inputs.
    xx = np.vstack([x, y])
    zz = np.vstack([sets["fit"][1], z])
    joint = np.column_stack([xx, zz]) / np.sqrt(2)
    probe = np.column_stack([t, tz]) / np.sqrt(2)
    all_r = model.join(r, f)
    refit, report["refit"] = model.choose_head(joint, all_r.votes, probe, u, "full refit")
    b, report["refit_bias"] = model.choose_bias(
        model.classify(joint, refit)[all_r.row],
        all_r,
        model.classify(probe, refit)[u.row],
        u,
        n,
        "full refit offset",
    )
    state = {
        **enc.to_arrays(),
        **merge("main_", main),
        **merge("history_", hist),
        **merge("local_", local),
        "initial": head,
        "patch": patch,
        "refit": refit,
        "refit_bias": b,
    }
    return state, report


def freeze(args):
    check_before_selection(args.cache)
    if args.lock.exists() or (args.cache / STATE).exists():
        raise FileExistsError("Use a new selection and parameter path")
    labels, n, parts = data.load(args.root)
    record = dict(
        code=code(),
        split=split_record(parts),
        dimensions=dict(classes=len(labels), readers=n),
        features={},
    )
    fit = {}
    enc = None
    for k in capture.TRAIN:
        raw, record["features"][k] = capture.read(args.cache, k, parts[k])
        if k == "fit":
            enc = model.Encoding.fit(raw)
        fit[k] = (*enc.features(raw), model.ratings(parts[k], n, len(labels)))
        del raw
    state, summary = learn(fit, n, enc)
    record.update(summary)
    if code() != record["code"]:
        raise ValueError("Changed recipe during fitting")
    check_before_selection(args.cache)
    atomic_npz(args.cache / STATE, **state)
    record["parameters"] = digest(args.cache / STATE)
    verify_state(args.cache, record)
    args.lock.parent.mkdir(exist_ok=True, parents=True)
    write_new(args.lock, record)
    print("Decision record", digest(args.lock))


def participant_indices(items):
    """Produce assignments independently of judgment values."""
    return np.repeat(np.arange(len(items)), [len(t.votes) for t in items]), np.array(
        [g for t in items for g, _ in t.votes], dtype=np.int64
    )


def predict(state, x, z, installed, row, reader):
    if not (len(row) and len(reader) == len(row) and len(x) == len(z)):
        raise ValueError("Expected aligned inputs")
    prior = model.classify(x, state["initial"])
    update = prior + z @ state["patch"]
    refit = model.classify(np.column_stack([x, z]) / np.sqrt(2), state["refit"])
    base, write, refit = prior[row], update[row], refit[row]
    blind = write if installed else base
    main = arrays(state, "main_")
    local = arrays(state, "local_")
    personal = model.all_scores(blind, reader, main)
    only = model.all_scores(base, reader, local)
    wrong = model.all_scores(blind, (reader + 1) % len(main["bias"]), main)
    scores = dict(
        base=base,
        write=write,
        blind=blind,
        refit=refit,
        refit_table=refit + state["refit_bias"][reader],
        wrong_reader=wrong["enabled"],
        local=only["enabled"],
        local_table=only["table"],
        **personal,
    )
    calls = dict(eligible=main["enabled"][reader], local_eligible=local["enabled"][reader])
    for name, tighten in (("plain", False), ("tight", True)):
        chosen, calls[name] = model.decide(blind, reader, main, tighten=tighten)
        if not np.array_equal(chosen, scores["enabled"].argmax(axis=1)):
            raise ArithmeticError("Top label differed from the enabled specialist")
    if np.any(calls["tight"] & ~calls["plain"]) or np.any(calls["plain"] & ~calls["eligible"]):
        raise ArithmeticError("Calls should be nested")
    labels, calls["local"] = model.decide(base, reader, local, tighten=True)
    if not np.array_equal(labels, scores["local"].argmax(axis=1)):
        raise ArithmeticError("Local label changed")
    return scores, calls


def score(args):
    if args.out.exists():
        raise FileExistsError("Use an unused output path")
    labels, n, parts = data.load(args.root)
    record, state = validate_lock(args.lock, args.cache, parts)
    items = parts["test"]
    raw, signature = capture.read(args.cache, "test", items)
    r, reader = participant_indices(items)
    enc = model.Encoding.restore(state)
    x, z = enc.features(raw)
    scores, calls = predict(state, x, z, record["installed"], r, reader)
    # Confirm that the candidate really can be installed as a projection update
    # before revealing the held-out labels. This is a double precision check.
    delta = enc.lift(state["initial"], state["patch"])
    moved = raw["x"].astype(float) + raw["z"][:, enc.coords.slots].astype(float) @ delta.T
    shifted = dict(raw, x=moved)
    got = model.classify(enc.features(shifted)[0], state["initial"])
    want = model.classify(x, state["initial"]) + z @ state["patch"]
    err = float(
        np.max(np.abs((got - got.mean(1, keepdims=True)) - (want - want.mean(1, keepdims=True))))
    )
    if not np.isfinite(err) or err > 1e-7 or not np.array_equal(got.argmax(1), want.argmax(1)):
        raise ArithmeticError("The update cannot represent these class changes")
    targets = model.ratings(items, n, len(labels))
    if not np.array_equal(r, targets.row) or not np.array_equal(reader, targets.reader):
        raise ValueError("Unexpected assignment order")
    out = summarize(scores, calls, targets)
    out["history"] = history.score(scores, targets, arrays(state, "history_"))
    out.update(
        lock=digest(args.lock),
        features=signature,
        lift_error=err,
        certified_disagreements=dict(plain=0, tight=0, local=0),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, out)
    for k, v in out["methods"].items():
        print(k, v["correct"], f"{v['correct'] / len(r):.3%}", v["loss"])
    print(out["calls"])
    print(out["goals"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("cache/perspective"))
    p.add_argument("--cache", type=Path, default=Path("cache/reader"))
    p.add_argument("--lock", type=Path, default=Path("cache/reader/lock.json"))
    return p


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--out", type=Path, default=Path("runs/reader/summary.json"))
    a = cli.parse_args()
    (freeze if a.stage == "freeze" else score)(a)
