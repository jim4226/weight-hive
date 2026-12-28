"""Score 64 unrelated, unprompted passages at the committed Qwen endpoints.

Run on CPU, streaming over the full vocabulary. This reads committed decisions,
support examples and cached inputs. It never loads a Natural Instructions exam key.
"""

import argparse
from hashlib import sha256
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from . import (
    capture,
    edit,
    grade,
    paired_fit,
    paired_plan,
    paired_predict,
    physical,
    plan,
    plain_sources as source,
    plain_summary as summary,
    predict,
    registration,
    seal,
    tasks,
)
from .decide import Voter
from .fetch import ROOT

SPEC = plan.PUBLIC / "plain-protocol.json"
MODEL = "qwen"
TAGS = summary.TAGS
BATCH = 2
ROWS = np.array(source.POSITIONS) - 1


def spec():
    files = ("prospect/plain.py", "prospect/plain_summary.py", "prospect/physical.py")
    return tasks.serialize(
        dict(
            documents=capture.sha(source.LOCK),
            pairs=paired_predict.lock(),
            files={p: capture.sha(Path(p)) for p in files},
            batch=BATCH,
            arms=TAGS,
        )
    )


def checked():
    if spec() != SPEC.read_bytes():
        raise ValueError("Unregistered audit")
    return capture.sha(SPEC)


def recover(views, supplied, order, j, cap, deployments, tag):
    """Reconstruct only the shared vector. Never route the text to a specialist."""
    u = np.zeros(views[order[0]].x.shape[-1])
    for i, row in zip(order, deployments, strict=True):
        if row[1] == 1:
            task = views[i].part(slice(16))
            if tag == "distill":
                x, y = paired_fit.support(task)
                u = paired_fit.solve(x, y, cap, u)
            else:
                keys = stream_targets(task, u) if tag == "blind" else supplied[i][:16]
                u = edit.propose(task, keys, u, j, cap)
    return u


def stream_targets(own, u):
    from .stream import proxy

    return proxy(own, u)


def weights(voter, primary, paired):
    # Bind the exact main and additional paths. Only their deployment decisions
    # enter the reconstruction. Use the frozen panel predictions as a check.
    baseline = seal.load(MODEL, 0)
    if seal.digest(baseline) != primary[0]:
        raise ValueError("Stale original checkpoint")
    stamp = predict.fingerprint(MODEL, "cuda", registration.check())
    if baseline["stamp"].item() != stamp:
        raise ValueError("Different activation bank")
    cap = 0.02 * float(baseline["norm"]) / np.linalg.norm(voter.axis)
    x, q = predict.bank(capture, voter.machine)
    y = {k: np.asarray(r) for k, r in enumerate(tasks.load("practice")) if k in plan.STUDY}
    rows = {key: [] for key in TAGS}
    for k, (_, _, j, panel, order) in enumerate(plan.runs(), 1):
        first = seal.load(MODEL, k)
        second = paired_predict.unpack(MODEL, k)
        if seal.digest(first) != primary[k] or seal.digest(second) != paired[k - 1]:
            raise ValueError("Modified decision file")
        access = {i: x[i] for i in order}
        supplied = {i: y[i] for i in order}
        for tag in TAGS:
            if tag == "distill":
                desired = second["panel"][paired_plan.POLICIES.index(tag), -1, j]
                choices = second["decisions"][paired_plan.OFFERED.index(tag)]
            else:
                idx = plan.TRAJECTORIES.index(tag)
                desired = first["panel"][idx, -1]
                choices = first["decisions"][idx]
            u = recover(
                access,
                supplied if tag in ("checked", "share") else None,
                order,
                j,
                cap,
                choices,
                tag,
            )
            got = np.stack([q[i].response(u, j) for i in panel])
            if not np.array_equal(got, desired):
                raise ValueError("Endpoint does not match the committed untouched panel")
            rows[tag].append(u)
    return np.vstack(
        [np.zeros(voter.machine.weight.shape[1]), *[np.stack(rows[tag]) for tag in TAGS]]
    )


def capture_text(m, passages):
    """Pure causal context, no chat template. Store each predecessor's features."""
    torch = m.torch
    buffers = {}

    def save(name):
        def grab(module, inputs):
            buffers[name] = inputs[0][:, ROWS].detach().double().numpy().copy()

        return grab

    f = m.core.layers[-1].mlp.down_proj.register_forward_pre_hook(save("z"))
    g = m.core.norm.register_forward_pre_hook(save("r"))
    try:
        m.core(input_ids=torch.as_tensor(passages[:, :-1]), use_cache=False)
    finally:
        f.remove()
        g.remove()
    return (buffers["z"], buffers["r"])


def component(r, a, dots, eps):
    """Exact RMS factor of every state for one position in float64."""
    return 1 / np.sqrt(np.mean((r[None, :] + dots[:, None] * a[None, :]) ** 2, axis=1) + eps)


def token_scores(base, slope, dots, den, truth, block=12):
    """Return full-vocabulary next-token loss and argmax for every update."""
    if (
        base.ndim != 1
        or slope.shape != base.shape
        or dots.ndim != 1
        or den.shape != dots.shape
        or not 0 <= truth < len(base)
        or block < 1
    ):
        raise ValueError("Unmatched next-token inputs")
    losses = np.empty(len(dots), np.float64)
    selected = np.empty(len(dots), np.int64)
    for lo in range(0, len(dots), block):
        part = slice(lo, lo + block)
        vals = dots[part, None] * slope[None, :]
        vals += base
        vals *= den[part, None]
        top = vals.argmax(axis=1)
        selected[part] = top
        vals -= vals[np.arange(len(vals)), top, None]
        negative = -vals[:, truth]
        np.exp(vals, out=vals)
        losses[part] = negative + np.log(vals.sum(1))
    if not np.isfinite(losses).all() or (losses < 0).any():
        raise ArithmeticError("Invalid loss")
    return losses, selected


def live(voter, fragments, matrix, head, gamma):
    """Audit full logits against live changes for two fixed passages."""
    m = voter.machine
    torch = m.torch
    z, r = capture_text(m, fragments)
    ids = torch.as_tensor(fragments[:, :-1])
    cases = [0]
    for i in range(len(TAGS)):
        start = 1 + 80 * i
        cases.append(next((k for k in range(start, start + 80) if np.any(matrix[k])), start))
    log = Counter(installs=0, restores=0, changed_installs=0, max_changed_weights=0)
    rows = {}
    for tag, idx in zip(("start", *TAGS), cases, strict=True):
        u = matrix[idx]
        changed = r + (z @ u)[:, :, None] * voter.axis
        changed = changed / np.sqrt(np.mean(changed**2, axis=-1, keepdims=True) + m.eps)
        expected = (changed * gamma) @ head.T
        with physical.installed(voter, u, None, log):
            hidden = m.core(input_ids=ids, use_cache=False).last_hidden_state[:, ROWS, :]
            actual = m.model.lm_head(hidden).double().numpy()
        rows[tag] = dict(
            index=idx,
            rows=int(np.prod(expected.shape[:2])),
            max_abs=float(np.max(np.abs(actual - expected))),
            changed_top1=int(np.sum(actual.argmax(-1) != expected.argmax(-1))),
        )
    return dict(patches=dict(log), scores=rows, restored=m.restored())


def evaluate(voter, matrix, passages, signature):
    """Record intermediate totals to support resumable CPU scoring."""
    m = voter.machine
    gamma = m.core.norm.weight.detach().double().numpy()
    head = m.model.lm_head.weight.detach().double().numpy()
    slope = head @ (gamma * voter.axis)
    names = [(j, t) for j in summary.DOMAINS for t in range(0, source.N, BATCH)]
    if len(passages) != 2 * source.N or source.N % BATCH:
        raise ValueError("Bad sample size")
    verified = live(voter, passages[[0, source.N]], matrix, head, gamma)
    if not (np.isfinite(slope).all() and verified["restored"]):
        raise ArithmeticError("Nonfinite readout")
    print("Physical pass complete", verified, flush=True)
    distinct, inverse = np.unique(matrix, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    start = time.monotonic()
    totals = {name: np.zeros((len(matrix), 3), np.float64) for name in summary.DOMAINS}
    for chunk, (name, idx) in enumerate(names):
        where = ROOT / "plain" / ("partial-" + signature) / f"{chunk}.json"
        if where.exists():
            small = json.loads(where.read_bytes())
            if tasks.hashed(small["numbers"]) != small["digest"]:
                raise ValueError("Stale partial sums")
            counts = np.asarray(small["numbers"])
        else:
            batch = passages[chunk * BATCH : (chunk + 1) * BATCH]
            z, r = capture_text(m, batch)
            dots = z.reshape(-1, z.shape[-1]) @ distinct.T
            r = r.reshape(-1, r.shape[-1])
            base = (r * gamma) @ head.T
            targets = batch[:, source.POSITIONS].ravel()
            counts = np.zeros((len(matrix), 3), np.float64)
            for body, frozen, truth, t in zip(r, base, targets, dots, strict=True):
                den = component(body, voter.axis, t, m.eps)
                loss, answer = token_scores(frozen, slope, t, den, truth)
                answer = answer[inverse]
                counts[:, 0] += loss[inverse]
                counts[:, 1] += answer == truth
                counts[:, 2] += answer != answer[0]
            values = counts.tolist()
            grade.write(where.parent, where.name, dict(numbers=values, digest=tasks.hashed(values)))
        if counts.shape != totals[name].shape or not np.isfinite(counts).all():
            raise ValueError("Bad partial")
        totals[name] += counts
        print(
            name,
            idx + BATCH,
            "of",
            source.N,
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )

    def record(row):
        return [float(row[0]), int(row[1]), int(row[2])]

    data = {}
    for name, total in totals.items():
        rows = {"start": record(total[0])}
        for i, tag in enumerate(TAGS):
            rows[tag] = [record(r) for r in total[1 + 80 * i : 1 + 80 * (i + 1)]]
        data[name] = rows
    return dict(
        vocabulary=len(slope),
        distinct=len(distinct),
        live=verified,
        rows=data,
        summary=summary.aggregate(data),
    )


def run(assets, primary, paired):
    tag = checked()
    m = capture.start(assets, "cpu")
    voter = Voter(m)
    prep = json.loads(primary.read_bytes())
    more = json.loads(paired.read_bytes())
    if prep["protocol"] != registration.check() or more["source"] != paired_predict.lock():
        raise ValueError("Unexpected study version")
    pr = prep["experiments"][MODEL]["hashes"]
    sc = more["experiments"][MODEL]
    with m.torch.inference_mode():
        fragments = source.load()
        matrix = weights(voter, pr, sc)
        info = dict(
            model=MODEL,
            source=tag,
            primary=capture.sha(primary),
            paired=capture.sha(paired),
            states=sha256(matrix.astype("<f8").tobytes()).hexdigest(),
        )
        out = evaluate(voter, matrix, fragments, tasks.hashed(info))
        grade.write(plan.OUTPUT, "plain.json", info | out)
        print("Completed", len(matrix), "endpoints including start")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--register", action="store_true")
    p.add_argument("--primary", type=Path, default=seal.SEAL)
    p.add_argument("--paired", type=Path, default=paired_plan.SEAL)
    a = p.parse_args()
    if a.register:
        with SPEC.open("xb") as f:
            f.write(spec())
        print(checked())
    else:
        run(a.assets, a.primary, a.paired)
