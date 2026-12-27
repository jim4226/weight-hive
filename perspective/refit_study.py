"""Freeze validation choices, then separately score an explicitly reused test."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from hive.intent_data import digest
from scope.study import write_new
from . import capture, model, refit_fit as fit, refit_metrics, refit_models, study

STATE = fit.CACHE / "parameters.npz"
RUN = Path("runs/refit_reader")
LOCK = RUN / "lock.json"
OUT = RUN / "summary.json"


def code():
    h = sha256(fit.recipe().encode())
    for name in ("refit_study.py", "refit_models.py", "refit_metrics.py"):
        h.update(Path(__file__).with_name(name).read_text(encoding="utf8").encode())
    return h.hexdigest()


def provenance():
    return dict(
        code=code(),
        reader_lock=digest(fit.LOCK),
        reader_summary=digest(fit.SOURCE / "summary.json"),
        history=digest(fit.HISTORY),
        folds=model.FOLDS,
        reused_test=True,
    )


def inputs(split, items, old, prior, signature):
    raw, actual = capture.read(fit.BASE, split, items)
    if signature != actual:
        raise ValueError("Expected the original feature archive")
    row, reader = study.participant_indices(items)
    x, z = model.Encoding.restore(prior).features(raw)
    refit = model.classify(np.column_stack([x, z]) / np.sqrt(2), prior["refit"])
    start = model.classify(x, prior["initial"])
    if old["installed"]:
        start += z @ prior["patch"]
    previous = model.all_scores(start[row], reader, study.arrays(prior, "main_"))["enabled"]
    return refit, row, reader, previous


def match(report, archived):
    if report["correct"] != archived["correct"] or not np.isclose(
        report["loss"], archived["loss"], rtol=0, atol=1e-10
    ):
        raise ValueError("Could not reproduce a reference prediction summary")


def verify(record, n, k):
    changed = any(record[key] != v for key, v in provenance().items())
    if changed or digest(STATE) != record["parameters"]:
        raise ValueError("Refit choices, code or underlying files changed")
    with np.load(STATE, allow_pickle=False) as f:
        state = dict(f)
    if any(not np.isfinite(v).all() for v in state.values()):
        raise ValueError("Invalid frozen parameters")
    for key, flag, selection in (
        ("bank", "enabled", "soft"),
        ("hard", "hard_enabled", "hard"),
        ("direct", "direct_enabled", "direct"),
    ):
        if (
            state[key].shape != (n, k, k)
            or state[flag].shape != (n,)
            or state[flag].dtype.kind != "b"
            or int(state[flag].sum()) != record[selection]["enabled"]
        ):
            raise ValueError("Incorrect reader matrices or permissions")
    return state


def freeze():
    if any(path.exists() for path in (LOCK, STATE, OUT)):
        raise FileExistsError("Need a fresh refit run")
    record = provenance()
    old, prior, parts = fit.original(capture.TRAIN)
    n, k = old["dimensions"]["readers"], old["dimensions"]["classes"]
    training = model.join(*(model.ratings(parts[p], n, k) for p in ("fit", "feedback")))
    oof, fitted = fit.read_history(training.votes.shape)
    valid, row, reader, previous = inputs(
        "tune", parts["tune"], old, prior, old["features"]["tune"]
    )
    target = model.ratings(parts["tune"], n, k)
    state, selection = refit_models.learn(oof, fitted, training, valid, target, prior["refit_bias"])
    scores = refit_models.predict(valid[row], reader, state, prior["refit_bias"], previous)
    validation = {key: model.report(v, target.y) for key, v in scores.items()}
    match(validation["blind"], old["refit"]["selected"])
    match(validation["original"], old["refit_bias"]["selected"])
    match(validation["previous"], old["main"]["validation"])
    if record != provenance():
        raise ValueError("Changed recipe or data during selection")
    atomic_npz(STATE, **state)
    record.update(
        history_rows=len(training),
        validation_rows=len(target),
        validation=validation,
        parameters=digest(STATE),
        **selection,
    )
    verify(record, n, k)
    RUN.mkdir(parents=True, exist_ok=True)
    write_new(LOCK, record)
    print("Validation record", digest(LOCK), flush=True)


def score():
    if OUT.exists():
        raise FileExistsError(OUT)
    lock = digest(LOCK)
    record = json.loads(LOCK.read_bytes())
    old, prior, parts = fit.original(("test",))
    n, k = old["dimensions"]["readers"], old["dimensions"]["classes"]
    state = verify(record, n, k)
    reference = json.loads((fit.SOURCE / "summary.json").read_bytes())
    if reference["lock"] != record["reader_lock"]:
        raise ValueError("The original summary belongs to another run")
    items = parts["test"]
    blind, row, reader, previous = inputs("test", items, old, prior, reference["features"])
    scores = refit_models.predict(blind[row], reader, state, prior["refit_bias"], previous)
    target = model.ratings(items, n, k)
    if not np.array_equal(target.row, row) or not np.array_equal(target.reader, reader):
        raise ValueError("Changed assignment order")
    result = refit_metrics.summarize(scores, target)
    for new, earlier in (("blind", "refit"), ("original", "refit_table"), ("previous", "enabled")):
        match(result["methods"][new], reference["methods"][earlier])
    if digest(LOCK) != lock or record["code"] != code():
        raise ValueError("Lock or source changed during evaluation")
    result.update(lock=lock, features=reference["features"])
    write_new(OUT, result)
    print("Reused test record", digest(OUT))
    print(result["goals"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    (freeze if cli.parse_args().stage == "freeze" else score)()
