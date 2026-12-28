"""Check 1.5B edits at fixed batch layouts and measure BF16 layout sensitivity.

The FP32 comparison allows 0.001 absolute error per digit logit and A/B margin.
A changed vote or answer is always counted, even inside that tolerance. The
comparison across different BF16 batch layouts is descriptive and has no cutoff.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hive.online_data import FeatureReader
from . import (
    capture,
    decide,
    pace,
    physical,
    plan,
    registration,
    scale,
    seal,
    stream,
    tasks,
    teacher,
)

MODEL = "large"
LIMITS = dict(absolute_digit_logit=0.001, absolute_ab_margin=0.001, disagreements=0)


@dataclass
class Comparison:
    rows: int = 0
    disagreements: int = 0
    max_margin_error: float = 0.0

    def add(self, a, b):
        self.max_margin_error = max(self.max_margin_error, physical.difference(a, b))
        self.rows += len(a)
        self.disagreements += int(np.count_nonzero((a > 0) != (b > 0)))


def margin(m, raw):
    return (raw @ m.d) / np.sqrt(np.mean(raw**2, axis=1) + m.eps)


def recapture(m, archived, panel, order):
    """Make exactly the 44 four-prompt batches and one panel used by physical.replay.

    Capture unpatched features and true FP32 outputs together. Keep the 11 panel
    rows in one ordered batch, including their original padding companions.
    """
    m.restored()
    batches = [archived[key] for key in order] + [physical.panel_probe(archived, panel)]
    fixed, scores = {}, []
    unedited, across = Comparison(), Comparison()
    stats = dict(batches=len(batches), changed_z_rows=0, changed_r_rows=0, max_z=0.0, max_r=0.0)

    def keep_output(module, args, output):
        logits = output.last_hidden_state[:, -1] @ m.outputs.T
        scores.append(logits.double().cpu().numpy())

    hook = m.core.register_forward_hook(keep_output)
    try:
        with FeatureReader(m.core) as reader:
            for index, original in enumerate(batches):
                obs = reader(m.encode(original.prompts))
                if len(scores) != 1:
                    raise ValueError("Expected one intact forward pass")
                logits = scores.pop()
                z, r = obs.z.astype(float), obs.residual.astype(float)
                unedited.add(logits[:, 1] - logits[:, 0], margin(m, r))
                across.add(margin(m, original.r), margin(m, r))
                for key, previous, fresh in (("z", original.z, z), ("r", original.r, r)):
                    err = physical.difference(previous, fresh)
                    stats["max_" + key] = max(stats["max_" + key], err)
                    stats[f"changed_{key}_rows"] += int(np.any(previous != fresh, axis=1).sum())
                if index < len(order):
                    fixed[order[index]] = physical.Probe(original.prompts, z, r)
                else:
                    for k, task in enumerate(panel):
                        fixed[task] = physical.Probe(
                            (original.prompts[k],), z[k : k + 1], r[k : k + 1]
                        )
    finally:
        hook.remove()
    m.restored()
    stats["same_batch_unedited"] = asdict(unedited)
    stats["archive_vs_fixed_unedited"] = asdict(across)
    return fixed, stats


def patched_margin(voter, probe, u, policy):
    """Compare like-for-like normalized margins, including the policy's effect on RMS."""
    raw = probe.r + np.outer(probe.z @ u, voter.axis)
    if policy is not None:
        raw += (probe.z @ policy.state.T) @ policy.bank.T
    return margin(voter.machine, raw)


def batch_effects(tag, voter, data, archived, fixed, panel, order, norm):
    """Change only the upstream batch. Hold every parent, candidate and clone fixed."""
    policy = teacher.Student(voter, 0.01 * norm) if tag == "student" else None
    weights = data[tag + "_weights"]
    rows = data["decisions"][plan.TRAJECTORIES.index(tag)]
    results = {k: Comparison() for k in ("parent", "candidate", "return", "panel")}
    panels = [physical.panel_probe(layout, panel) for layout in (archived, fixed)]

    def compare(kind, probes, u, state):
        results[kind].add(*(patched_margin(voter, p, u, state) for p in probes))

    for t, key in enumerate(order):
        if policy is not None:
            policy.state = data["policy_weights"][t]
        before, candidate = weights[t]
        pair = (archived[key], fixed[key])
        compare("parent", pair, before, policy)
        compare("candidate", pair, candidate, policy)
        if t in plan.CHECKS:
            compare("panel", panels, before, policy)
    # Only pre-vote student states were stored. The final audit determines the last state.
    if policy is not None:
        policy.choose(weights[-1, 0], stream.Report(*map(int, rows[-1, 2:6])).scores())
        policy.learn(stream.Report(*map(int, rows[-1, 6:])).scores())
    final = weights[-1, int(rows[-1, 1] == stream.SHARE)]
    compare("panel", panels, final, policy)
    for t, key in enumerate(order):
        fork = rows[t, 1] == stream.FORK
        u = weights[t, 1] if fork else final
        compare("return", (archived[key], fixed[key]), u, None if fork else policy)
    return {k: asdict(v) for k, v in results.items()}


def assess(policies, unedited):
    """Keep discrepancies across layouts out of the fixed-layout error test."""
    checks = [unedited] + [s for p in policies.values() for s in p["answers"].values()]
    votes = [p["votes"] for p in policies.values()]
    return dict(
        margins_within_limit=all(
            s["max_margin_error"] <= LIMITS["absolute_ab_margin"] for s in checks
        ),
        logits_within_limit=all(
            max(v["max_observed_error"], v["max_neutral_error"]) <= LIMITS["absolute_digit_logit"]
            for v in votes
        ),
        same_batch_answers_match=all(s["disagreements"] == 0 for s in checks),
        raw_digit_winners_match=all(v["digit_winner_disagreements"] == 0 for v in votes),
        votes_match=all(
            not any(
                v[key]
                for key in (
                    "suggestion_disagreements",
                    "deployment_disagreements",
                    "replay_disagreements",
                )
            )
            for v in votes
        ),
        archived_answers_match=all(
            s["archived_disagreements"] == 0
            for p in policies.values()
            for s in p["answers"].values()
        ),
    )


def run(assets, device):
    from . import large

    dest = plan.OUTPUT / "large-physical.json"
    if dest.exists():
        raise FileExistsError("Use a fresh physical replay destination")
    spec, supplement = registration.check(), large.check()
    baseline = seal.load(MODEL, 0)
    data = seal.load(MODEL, physical.KEY)
    stamp = large.fingerprint()
    if baseline["stamp"].item() != stamp or data["stamp"].item() != stamp:
        raise ValueError("Supplementary trajectory inputs changed")
    fold, seed, flip, panel, order = next(plan.runs())
    if (fold, seed, flip) != (0, 0, 0):
        raise ValueError("Unexpected first trajectory")
    seal.verify(data, baseline["controls"][flip, 0], panel, order)
    report = dict(
        protocol=spec,
        supplement=supplement,
        model=MODEL,
        device=device,
        prediction_device=baseline["device"].item(),
        trajectory=physical.KEY,
        fold=fold,
        seed=seed,
        flip=flip,
        source=stamp,
        baseline=seal.digest(baseline),
        prediction=seal.digest(data),
        verifier=capture.sha(Path(__file__)),
        replay_source=capture.sha(Path(physical.__file__)),
        offsets=physical.ROWS,
        panel_offset=physical.ROWS[0],
        checkpoints=plan.CHECKS,
        policies={},
        limits=LIMITS,
        archive_batch=scale.BATCH,
        task_batch=len(physical.ROWS),
        panel_batch=len(panel),
        vote_batch=len(decide.ORDERS),
        batch_effects={},
    )
    m = scale.start(assets, device)
    pace.throttle(m)
    report["torch"] = str(m.torch.__version__)
    norm = float(baseline["norm"])
    if not np.isclose(float(m.weight.double().norm()), norm, rtol=1e-9):
        raise ValueError("Projection norm changed")
    tail = [m.weight, m.core.norm.weight, m.outputs, m.digit_outputs]
    if (
        any(a.dtype != m.torch.float32 for a in tail)
        or m.core.embed_tokens.weight.dtype != m.torch.bfloat16
    ):
        raise ValueError("Expected the registered BF16 backbone and FP32 final projection")
    archived = physical.probes(scale, m, tasks.load("inputs"), flip)
    voter = decide.Voter(m)
    with m.torch.inference_mode():
        fixed, report["layouts"] = recapture(m, archived, panel, order)
        print("Unmodified batch check", report["layouts"], flush=True)
        for tag in physical.TAGS:
            report["policies"][tag] = physical.replay(
                tag, voter, data, fixed, panel, order, flip, norm
            )
            report["batch_effects"][tag] = batch_effects(
                tag, voter, data, archived, fixed, panel, order, norm
            )
            print(tag, report["policies"][tag], report["batch_effects"][tag], flush=True)
    report["checks"] = assess(report["policies"], report["layouts"]["same_batch_unedited"])
    report["restored"] = m.restored()
    if (
        not report["restored"]
        or registration.check() != spec
        or large.check() != supplement
        or large.fingerprint() != stamp
        or capture.sha(Path(__file__)) != report["verifier"]
        or capture.sha(Path(physical.__file__)) != report["replay_source"]
        or seal.digest(seal.load(MODEL, 0)) != report["baseline"]
        or seal.digest(seal.load(MODEL, physical.KEY)) != report["prediction"]
    ):
        raise RuntimeError("Inconsistent replay or changed source")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(tasks.serialize(report))
    print("Recorded physical replay", dest, report["checks"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cuda",), default="cuda")
    args = cli.parse_args()
    run(args.assets, args.device)
