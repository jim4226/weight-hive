"""Transport saved shared edits without additional fitting or external grading."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from prospect import (
    capture,
    edit,
    pace,
    paired_fit,
    paired_plan,
    paired_predict,
    physical,
    plan,
    predict,
    registration,
    seal,
    stream,
    tasks,
)
from . import data

ARMS = ("checked", "rule_checked", "share", "blind", "distill", "broadcast")
MEASURES = ("AB", "BA", "CD", "CD*", "ABCD")
BATCH = 10
SPEC = data.PUBLIC / "plan.json"
LOCAL = os.environ.get("WH_LOCAL_REPLICA") == "1"
MAIN = plan.OUTPUT / "local-commitment.json" if LOCAL else seal.SEAL
PAIRS = plan.OUTPUT / "local-pairs-commitment.json" if LOCAL else paired_plan.SEAL
COMMITMENT = (Path("runs/beyond") if LOCAL else data.PUBLIC) / "commitment.json"
RUNS = 80
ADDED = len(ARMS) * (len(plan.CHECKS) - 1) * RUNS
ARTIFACTS = (
    "beyond/data.py",
    "beyond/predict.py",
    "beyond/grade.py",
    "beyond/analysis.py",
    "beyond/inputs.json",
    "beyond/plan.md",
    "prospect/physical.py",
    "hive/online_data.py",
)


def config():
    return tasks.serialize(
        dict(
            original=registration.check(),
            secondary=paired_predict.lock(),
            inputs=capture.sha(data.CATALOG),
            files={f: capture.sha(Path(f)) for f in ARTIFACTS},
            batch=BATCH,
            arms=ARMS,
            rotations=MEASURES,
            size=[len(data.subjects()), data.N],
            steps=plan.CHECKS,
        )
    )


def context():
    if SPEC.read_bytes() != config():
        raise ValueError("Different registered source or data")
    return {
        "plan": capture.sha(SPEC),
        "main": capture.sha(MAIN),
        "paired": capture.sha(PAIRS),
    }


def recover(x, y, order, j, cap, records, tag):
    """Save a new vector only on a shared write. Forks stay with their old sources."""
    u = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
    answer = [u]
    for t, (i, row) in enumerate(zip(order, records, strict=True), 1):
        if row[1] == stream.SHARE:
            sample = x[i].part(slice(16))
            if tag in paired_plan.OFFERED:
                X, residual = paired_fit.support(sample)
                u = paired_fit.solve(X, residual, cap, u)
            else:
                labels = stream.proxy(sample, u) if tag == "blind" else y[i][:16]
                u = edit.propose(sample, labels, u, j, cap)
        if t in plan.CHECKS:
            answer.append(u)
    return np.stack(answer)


def histories(m, name, source, axis):
    """Match every transported state to its original set of panel answers."""
    main = json.loads(MAIN.read_bytes())["experiments"][name]["hashes"]
    paired = json.loads(PAIRS.read_bytes())["experiments"][name]
    initial = seal.load(name, 0)
    if (
        seal.digest(initial) != main[0]
        or initial["stamp"].item()
        != predict.fingerprint(name, "cuda", registration.check())
        or initial["norm"].item() != m.weight.double().norm().item()
    ):
        raise ValueError("Model or activation bank changed")
    budget = 0.02 * initial["norm"].item()
    cap = budget / np.linalg.norm(axis)
    practice, bank = predict.bank(source, m)
    y = {
        i: np.asarray(k)
        for i, k in enumerate(tasks.load("practice"))
        if i in plan.STUDY
    }
    states = {tag: [] for tag in ARMS}
    for k, (_, _, j, panel, order) in enumerate(plan.runs(), 1):
        h, a = seal.load(name, k), paired_predict.unpack(name, k)
        if seal.digest(h) != main[k] or seal.digest(a) != paired[k - 1]:
            raise ValueError("A deployment record changed")
        for tag in ARMS:
            if tag in paired_plan.OFFERED:
                saved = a["panel"][paired_plan.POLICIES.index(tag), :, j]
                records = a["decisions"][paired_plan.OFFERED.index(tag)]
            else:
                i = plan.TRAJECTORIES.index(tag)
                saved = h["panel"][i]
                records = h["decisions"][i]
            keys = y if tag in ("checked", "rule_checked", "share") else None
            vectors = recover(practice, keys, order, j, cap, records, tag)
            got = np.stack(
                [np.stack([bank[i].response(v, j) for i in panel]) for v in vectors]
            )
            if not np.array_equal(got, saved):
                raise ValueError(f"Incorrect state for {tag}, path {k}")
            states[tag].append(vectors[1:])

    # [base, then policy × history × noninitial time]
    W = np.vstack(
        [np.zeros_like(states[ARMS[0]][0][0]), *[np.vstack(states[k]) for k in ARMS]]
    )
    if W.shape != (1 + ADDED, m.weight.shape[1]):
        raise ValueError("Unexpected state matrix")
    return W, budget


def rows(m):
    ids = [m.tokenizer.encode(s, add_special_tokens=False) for s in "ABCD"]
    if any(len(v) != 1 for v in ids) or len(set(x[0] for x in ids)) != 4:
        raise ValueError("Expected four distinct codes")
    outputs = m.model.lm_head.weight[[idx[0] for idx in ids]].detach().clone()
    scale = m.core.norm.weight.detach().double().cpu().numpy()
    g = outputs.double().cpu().numpy() * scale
    d = g[1] - g[0]
    if not np.allclose(d, m.d, rtol=1e-11, atol=1e-13):
        raise ValueError("Different starting direction")
    return outputs, g


def encoding(g, state, budget, original):
    cd = edit.axis(g[3] - g[2])
    cap = budget / np.linalg.norm(cd)
    translated = paired_fit.norm_bound(state.T, cap).T
    if np.max(np.linalg.norm(translated, axis=1)) > cap * (1 + 1e-9):
        raise ValueError("Transfer cap failed")
    if np.max(np.linalg.norm(state, axis=1)) * np.linalg.norm(original) > budget * (
        1 + 1e-9
    ):
        raise ValueError("Task cap failed")
    info = {
        "ba": float((g[1] - g[0]) @ original),
        "dc": float((g[3] - g[2]) @ original),
        "reprojected": int(np.sum(np.linalg.norm(state, axis=1) > cap)),
        "directions_norm_ratio": float(np.linalg.norm(cd) / np.linalg.norm(original)),
        "states": seal.digest({"vectors": state}),
    }
    return translated, cd, info


def prompts(items, symbols):
    return [data.prompt(q, symbols, j) for j in range(len(symbols)) for q in items]


def features(m, inputs):
    from hive.online_data import FeatureReader

    lens = m.tokenizer(inputs, add_special_tokens=False)["input_ids"]
    order = np.argsort([len(t) for t in lens], kind="stable")
    z = np.empty((len(order), m.weight.shape[1]), np.float64)
    r = np.empty((len(order), m.weight.shape[0]), np.float64)
    with FeatureReader(m.core) as reader:
        for k in range(0, len(order), BATCH):
            batch = order[k : k + BATCH]
            encoded = m.encode([inputs[i] for i in batch])
            if encoded.input_ids.shape[1] > 2048:
                raise ValueError("Prompt too long")
            sample = reader(encoded)
            z[batch], r[batch] = sample.z, sample.residual
    return z, r, order[:BATCH]


def rotated(scores, symbols):
    """Align scores per rotation and count each prompt as one decision."""
    if (
        scores.ndim != 3
        or scores.shape[1] % len(symbols)
        or scores.shape[-1] != len(symbols)
    ):
        raise ValueError("Bad rotation dimensions")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    L = len(symbols)
    shaped = scores.reshape(len(scores), L, -1, L)
    one = (np.argmax(shaped, axis=3) + np.arange(L)[None, :, None]) % L
    combined = sum(np.roll(shaped[:, j], j, axis=2) for j in range(L))
    group = np.argmax(combined, axis=2)[:, None, :]
    return np.concatenate([one, group], axis=1).astype(np.uint8)


def forward(z, r, g, axis, states, eps):
    """All logits share a positive denominator. Use original RMS for aligned means."""
    norm = np.sqrt(np.mean(r**2, axis=1) + eps)
    baseline = (r @ g.T) / norm[:, None]
    change = (states @ z.T) / norm
    return baseline[None, :, :] + change[:, :, None] * (g @ axis)


def probe(m, u, axis, outputs, g, z, r, batch, inputs, log):
    """One original batch for each subject and code, with ordinary model weights."""
    voter = SimpleNamespace(machine=m, axis=axis)
    prompts = [inputs[i] for i in batch]
    residual = r[batch] + np.outer(z[batch] @ u, axis)
    logits = (residual @ g.T) / np.sqrt(np.mean(residual**2, 1, keepdims=True) + m.eps)
    with physical.installed(voter, u, None, log):
        actual = physical.forward(m, prompts, outputs)
    log["questions"] += len(batch)
    log["disagreements"] += int(np.sum(logits.argmax(1) != actual.argmax(1)))
    log["max_error"] = max(log["max_error"], physical.difference(actual, logits))


def one_subject(m, subject, states, g, outputs, orig, translated, cd):
    values = data.read(subject)
    log = dict(
        installs=0,
        restores=0,
        changed_installs=0,
        max_changed_weights=0,
        disagreements=0,
        questions=0,
        max_error=0.0,
    )
    out = {}
    # First nonzero checked endpoint. Fall back to the largest state if none.
    candidates = np.flatnonzero(np.linalg.norm(states[4 : 4 * RUNS + 1 : 4], axis=1))
    k = int(
        4 * (1 + candidates[0])
        if len(candidates)
        else np.linalg.norm(states, axis=1).argmax()
    )
    for symbols in data.FORMATS:
        inputs = prompts(values, symbols)
        z, r, batch = features(m, inputs)
        idx = ["ABCD".index(s) for s in symbols]
        for measure in ["CD", "CD*"] if symbols == "CD" else [symbols]:
            a, v = (cd, translated) if measure == "CD*" else (orig, states)
            scores = forward(z, r, g[idx], a, v, m.eps)
            out[measure] = rotated(scores, symbols)
            probe(m, v[k], a, outputs[idx], g[idx], z, r, batch, inputs, log)
    return dict(**out, audit=np.array(tasks.serialize(log).decode("utf8")))


def dest(model, key):
    return data.ROOT / model / (key + ".npz")


def stamp(name, key, info):
    return tasks.hashed([context(), name, key, info])


def read(model, subject, meta):
    with np.load(dest(model, subject), allow_pickle=False) as raw:
        d = {k: raw[k] for k in raw.files}
    if set(d) != set(MEASURES) | {"stamp", "audit"} or d["stamp"].item() != stamp(
        model, subject, meta
    ):
        raise ValueError("Unexpected forecast record")
    for tag in MEASURES:
        n = len(tag.strip("*"))
        if (
            d[tag].shape != (1 + ADDED, n + 1, data.N)
            or d[tag].dtype != np.uint8
            or d[tag].max() >= n
        ):
            raise ValueError("Invalid predictions")
    if not np.array_equal(d["CD"][0], d["CD*"][0]):
        raise ValueError("Counterfactual moved original checkpoint")
    log = json.loads(d["audit"].item())
    if (
        log["installs"] != log["restores"]
        or log["restores"] != len(MEASURES)
        or log["questions"] != len(MEASURES) * BATCH
    ):
        raise ValueError("Incomplete replay")
    return d


def notes(model):
    return data.ROOT / model / "stats.json"


def run(name, assets):
    from direct.run import atomic_npz

    context()
    source = predict.engine(name)
    m = source.start(assets, "cuda")
    pace.throttle(m)
    with m.torch.inference_mode():
        outputs, g = rows(m)
        original = edit.axis(m.d)
        W, limit = histories(m, name, source, original)
        Wcd, cd, info = encoding(g, W, limit, original)
        data.save(notes(name), tasks.serialize(info))
        for i, subject in enumerate(data.subjects()):
            begin = time.monotonic()
            path = dest(name, subject)
            if not path.is_file():
                record = one_subject(m, subject, W, g, outputs, original, Wcd, cd)
                atomic_npz(path, **record, stamp=np.array(stamp(name, subject, info)))
            d = read(name, subject, info)
            print(
                name,
                i + 1,
                subject,
                round(time.monotonic() - begin, 1),
                d["audit"].item().strip(),
                flush=True,
            )
        if not m.restored():
            raise ValueError("Model changed")


def manifest():
    subjects = data.subjects()
    report = {"source": context(), "models": {}}
    for model in plan.MODELS:
        info = json.loads(notes(model).read_bytes())
        logs, digests = [], []
        for key in subjects:
            d = read(model, key, info)
            digests.append(seal.digest(d))
            logs.append(json.loads(d["audit"].item()))
        total = {k: sum(log[k] for log in logs) for k in logs[0]}
        for k in ("max_error", "max_changed_weights"):
            total[k] = max(log[k] for log in logs)
        checks = dict(
            all_changed=total["changed_installs"] == total["installs"],
            restored=total["restores"] == total["installs"],
            predictions_match=total["disagreements"] == 0,
            within_001=total["max_error"] <= 0.001,
        )
        report["models"][model] = dict(
            info=info, hashes=digests, replay=total, checks=checks
        )
    return tasks.serialize(report)


def verify(path=COMMITMENT):
    if manifest() != path.read_bytes():
        raise ValueError("External predictions changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("register", "predict", "seal", "verify"))
    p.add_argument("--model", choices=plan.MODELS)
    p.add_argument("--assets", default=Path("assets"), type=Path)
    p.add_argument("--commitment", default=COMMITMENT, type=Path)
    args = p.parse_args()
    if args.command == "register":
        data.save(SPEC, config())
    elif args.command == "predict":
        if not args.model:
            p.error("Expected --model")
        run(args.model, args.assets)
    elif args.command == "seal":
        data.save(args.commitment, manifest())
    else:
        verify(args.commitment)
    print("Verified", args.command)


if __name__ == "__main__":
    main()
