"""Replay the first trajectory on the actual final projection, without answer keys."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hive.live_check import merged
from . import capture, decide, plan, predict, registration, seal, stream, tasks, teacher
from .pace import throttle

KEY = 1
TAGS = ("checked", "student")
ROWS = (0, 13, 26, 39)  # Fixed offsets into each task's 48 evaluation prompts.


@dataclass(frozen=True)
class Probe:
    prompts: tuple
    z: np.ndarray
    r: np.ndarray


def probes(source, machine, units, flip):
    """Keep four final queries per task. No training prompts or answer keys are needed."""
    indices = sum(tasks.SIZE[:-1]) + np.asarray(ROWS)
    result = {}
    for i in plan.STUDY:
        raw = source.read(i)
        if not np.array_equal(raw["d"], machine.d) or float(raw["eps"]) != machine.eps:
            raise ValueError("Capture and live checkpoint differ")
        result[i] = Probe(
            tuple(capture.prompt(units[i], k, flip) for k in indices),
            raw["z"][flip, indices].astype(np.float64),
            raw["r"][flip, indices].astype(np.float64),
        )
    return result


def panel_probe(samples, panel):
    return Probe(
        tuple(samples[i].prompts[0] for i in panel),
        np.stack([samples[i].z[0] for i in panel]),
        np.stack([samples[i].r[0] for i in panel]),
    )


def difference(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ArithmeticError("Invalid replay comparison")
    return float(np.max(np.abs(a - b)))


@contextmanager
def installed(voter, u, policy, log):
    """Always start from the frozen parameter and install one complete snapshot."""
    m = voter.machine
    m.restored()
    torch = m.torch

    def tensor(arr):
        return torch.as_tensor(arr, dtype=torch.float64, device=m.dev)

    update = torch.outer(tensor(voter.axis), tensor(u))
    if policy is not None:
        update.addmm_(tensor(policy.bank), tensor(policy.state))
    patch = update.to(dtype=m.weight.dtype)
    if not bool(torch.isfinite(patch).all()):
        raise ArithmeticError("Non-finite weight change")
    try:
        with merged(m.weight, patch):
            changed = int(torch.count_nonzero(m.weight != m.original))
            if bool(torch.any(patch)) and not changed:
                raise ArithmeticError("An entire nonzero patch vanished at storage precision")
            log["installs"] += 1
            log["changed_installs"] += int(changed > 0)
            log["max_changed_weights"] = max(log["max_changed_weights"], changed)
            yield
    finally:
        if not m.restored():
            raise RuntimeError("Failed to restore original projection")
        log["restores"] += 1


def forward(m, prompts, outputs):
    hidden = m.core(**m.encode(prompts), use_cache=False).last_hidden_state[:, -1]
    return (hidden @ outputs.T).double().cpu().numpy()


@dataclass
class Answers:
    rows: int = 0
    disagreements: int = 0
    max_margin_error: float = 0.0
    archived_rows: int = 0
    archived_disagreements: int = 0
    replay_disagreements: int = 0

    def compare(self, voter, u, policy, probe, flip, archived):
        """Run with the physical patch active. Recompute RMS after *both* edit components."""
        m = voter.machine
        logits = forward(m, probe.prompts, m.outputs)
        live = logits[:, 1] - logits[:, 0]
        h = probe.r + np.outer(probe.z @ u, voter.axis)
        if policy is not None:
            h += (probe.z @ policy.state.T) @ policy.bank.T
        expected = (h @ m.d) / np.sqrt(np.mean(h**2, axis=1) + m.eps)
        self.max_margin_error = max(self.max_margin_error, difference(live, expected))
        # The registered binary predictor uses the numerator alone for its sign.
        replay = ((probe.r @ m.d + probe.z @ u) > 0).astype(np.uint8) ^ flip
        actual = (live > 0).astype(np.uint8) ^ flip
        self.rows += len(live)
        self.disagreements += int(np.count_nonzero(actual != replay))
        if archived is not None:
            if archived.shape != replay.shape:
                raise ValueError("Mismatched archived response dimensions")
            self.archived_rows += len(live)
            self.archived_disagreements += int(np.count_nonzero(actual != archived))
            self.replay_disagreements += int(np.count_nonzero(replay != archived))


@dataclass
class Votes:
    decisions: int = 0
    prompt_rows: int = 0
    digit_logits: int = 0
    digit_winner_disagreements: int = 0
    max_observed_error: float = 0.0
    max_neutral_error: float = 0.0
    replay_disagreements: int = 0
    suggestion_disagreements: int = 0
    deployment_disagreements: int = 0

    def compare(self, m, counts, expected, row):
        actual = [
            forward(m, decide.prompts(summary), m.digit_outputs)
            for summary in (counts, (counts[0],) * 3)
        ]
        self.max_observed_error = max(self.max_observed_error, difference(actual[0], expected[0]))
        self.max_neutral_error = max(self.max_neutral_error, difference(actual[1], expected[1]))
        self.replay_disagreements += int(decide.vote(*expected) != row[0])
        live = decide.vote(*actual)
        audit = stream.Report(*map(int, row[6:]))
        self.decisions += 1
        self.prompt_rows += sum(len(a) for a in actual)
        self.digit_logits += sum(a.size for a in actual)
        self.digit_winner_disagreements += sum(
            int(np.count_nonzero(a.argmax(1) != b.argmax(1)))
            for a, b in zip(actual, expected, strict=True)
        )
        self.suggestion_disagreements += int(live != row[0])
        self.deployment_disagreements += int(audit.accept(live) != row[1])


def replay(tag, voter, record, samples, panel, order, flip, norm):
    """Follow the archived path even if floating point changes a live vote."""
    if tag not in TAGS or not np.isfinite(norm) or norm <= 0:
        raise ValueError("Unexpected policy or norm")
    m = voter.machine
    idx = plan.TRAJECTORIES.index(tag)
    rows = record["decisions"][idx]
    old = record["old"][idx]
    parent = np.zeros(m.weight.shape[1])
    weights = record[tag + "_weights"]
    policy = teacher.Student(voter, 0.01 * norm) if tag == "student" else None
    if len(rows) != len(order) or weights.shape != (len(order), 2, len(parent)):
        raise ValueError("Incomplete trajectory")
    if policy is not None and record["policy_weights"].shape != (len(order), 3, len(parent)):
        raise ValueError("Incomplete student state")
    log = dict(installs=0, restores=0, changed_installs=0, max_changed_weights=0)
    votes = Votes()
    answers = {k: Answers() for k in ("parent", "candidate", "return", "panel")}
    held = panel_probe(samples, panel)
    clones = {}

    def checkpoint(t):
        if t in plan.CHECKS:
            frozen = record["panel"][idx, plan.CHECKS.index(t), :, ROWS[0]]
            with installed(voter, parent, policy, log):
                answers["panel"].compare(voter, parent, policy, held, flip, frozen)

    for t, key in enumerate(order):
        before, candidate = weights[t]
        if not np.array_equal(before, parent):
            raise ValueError("Unexpected shared edit history")
        if policy is not None:
            saved = record["policy_weights"][t]
            drift = difference(saved, policy.state)
            log["max_policy_state_error"] = max(log.get("max_policy_state_error", 0.0), drift)
            policy.state = saved
        checkpoint(t)
        row = rows[t]
        counts = stream.Report(*map(int, row[2:6])).scores()
        control = (counts[0],) * 3
        # Capture the original activations outside any physical installation.
        if policy is None:
            expected = [voter.logits(before, c) for c in (counts, control)]
        else:
            policy.choose(before, counts)  # Populate the slope for the next student step.
            expected = [policy.part(before, c)[0] for c in (counts, control)]
        with installed(voter, before, policy, log):
            votes.compare(m, counts, expected, row)
            answers["parent"].compare(voter, before, policy, samples[key], flip, old[0, t, ROWS])
        # Only checked stores all rejected counterfactuals. An unserved student proposal
        # is compared to the same frozen features without claiming an archived response.
        frozen = old[1, t, ROWS] if row[1] != stream.KEEP else None
        if tag == "checked":
            frozen = record["alternatives"][t, 1, plan.STUDY.index(key), ROWS]
        with installed(voter, candidate, policy, log):
            answers["candidate"].compare(voter, candidate, policy, samples[key], flip, frozen)
        if row[1] == stream.SHARE:
            parent = candidate
        elif row[1] == stream.FORK:
            clones[key] = candidate
        if policy is not None:
            # The last step provides the final student state, absent from the pre-vote trace.
            policy.learn(stream.Report(*map(int, row[6:])).scores())
        if (t + 1) % 11 == 0:
            print(tag, "replayed", t + 1, "decisions", flush=True)
    checkpoint(len(order))
    for t, key in enumerate(order):
        # A saved clone needs its own A/B vector only. The student component is
        # orthogonal to the A/B numerator and is used on shared parent calls.
        u = clones.get(key, parent)
        active = None if key in clones else policy
        with installed(voter, u, active, log):
            answers["return"].compare(voter, u, active, samples[key], flip, old[2, t, ROWS])
    log["clone_returns"] = len(clones) * len(ROWS)
    log["votes"] = asdict(votes)
    log["answers"] = {k: asdict(v) for k, v in answers.items()}
    return log


def run(model, assets, device):
    dest = plan.OUTPUT / f"{model}-physical.json"
    if dest.exists():
        raise FileExistsError("Use a fresh physical replay destination")
    spec = registration.check()
    baseline, data = seal.load(model, 0), seal.load(model, KEY)
    origin = baseline["device"].item()
    stamp = predict.fingerprint(model, origin, spec)
    if baseline["stamp"].item() != stamp or data["stamp"].item() != stamp:
        raise ValueError("Prediction sources changed")
    fold, seed, flip, panel, order = next(plan.runs())
    if (fold, seed, flip) != (0, 0, 0):
        raise ValueError("Unexpected first trajectory")
    seal.verify(data, baseline["controls"][flip, 0], panel, order)
    report = dict(
        protocol=spec,
        model=model,
        device=device,
        prediction_device=origin,
        trajectory=KEY,
        fold=fold,
        seed=seed,
        flip=flip,
        source=stamp,
        baseline=seal.digest(baseline),
        prediction=seal.digest(data),
        verifier=capture.sha(Path(__file__)),
        offsets=ROWS,
        panel_offset=ROWS[0],
        checkpoints=plan.CHECKS,
        policies={},
    )
    source = predict.engine(model)
    m = source.start(assets, device)
    throttle(m)
    report["torch"] = str(m.torch.__version__)
    if not np.isclose(float(m.weight.double().norm()), float(baseline["norm"]), rtol=1e-9):
        raise ValueError("Initial projection norm changed")
    samples = probes(source, m, tasks.load("inputs"), flip)
    voter = decide.Voter(m)
    with m.torch.inference_mode():
        for tag in TAGS:
            report["policies"][tag] = replay(
                tag, voter, data, samples, panel, order, flip, float(baseline["norm"])
            )
            print(tag, report["policies"][tag], flush=True)
    report["restored"] = m.restored()
    if (
        not report["restored"]
        or registration.check() != spec
        or predict.fingerprint(model, origin, spec) != stamp
        or capture.sha(Path(__file__)) != report["verifier"]
        or seal.digest(seal.load(model, 0)) != report["baseline"]
        or seal.digest(seal.load(model, KEY)) != report["prediction"]
    ):
        raise RuntimeError("Inconsistent replay or changed source")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(tasks.serialize(report))
    print("Recorded physical replay", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=plan.MODELS)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    run(args.model, args.assets, args.device)
