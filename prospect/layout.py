"""Post-hoc, key-free replay of the large model's original and smaller batch layouts.

By default replay every changed answer and matched controls. Use --all for every
comparison from the first physical check. Only aggregate diagnostics are saved.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import (
    capture,
    decide,
    pace,
    physical,
    plan,
    registration,
    scale,
    scale_check,
    seal,
    stream,
    tasks,
    teacher,
)


@dataclass(frozen=True)
class Position:
    prompts: tuple[str, ...]
    row: int


def original_positions(tokenizer, unit, flip=0):
    """Invert capture.capture's stable sort before applying the chat template."""
    per = sum(tasks.SIZE)
    text = [capture.prompt(unit, j, side) for side in (0, 1) for j in range(per)]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) != len(text) or len(text) % scale.BATCH or flip not in (0, 1):
        raise ValueError("Unexpected capture layout")
    order = np.argsort([len(s) for s in ids], kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    result = []
    for offset in physical.ROWS:
        index = flip * per + sum(tasks.SIZE[:-1]) + offset
        batch, row = divmod(int(inverse[index]), scale.BATCH)
        chunk = order[batch * scale.BATCH : (batch + 1) * scale.BATCH]
        result.append(Position(tuple(text[i] for i in chunk), row))
    return result


def positions(m, units, archived, panel, order):
    """Track positions independently for the two layouts, including panel padding."""
    original, fixed = {}, {}
    for task in (*order, *panel):
        slots = original_positions(m.tokenizer, units[task])
        for k, pos in enumerate(slots):
            if pos.prompts[pos.row] != archived[task].prompts[k]:
                raise ValueError("Wrong prompt after reversing the capture permutation")
            original[task, k] = pos
            if task in order:
                fixed[task, k] = Position(archived[task].prompts, k)
    held = physical.panel_probe(archived, panel)
    for k, task in enumerate(panel):
        fixed[task, 0] = Position(held.prompts, k)
    return original, fixed


@dataclass(frozen=True, eq=False)
class Patch:
    u: np.ndarray
    bank: np.ndarray | None = None
    state: np.ndarray | None = None

    @property
    def policy(self):
        return self if self.state is not None else None


@dataclass(frozen=True)
class Case:
    tag: str
    role: str
    step: int
    task: int
    slot: int
    patch: Patch
    saved: int | None
    original: float
    fixed: float

    @property
    def identity(self):
        return self.tag, self.role, self.step, self.task, physical.ROWS[self.slot]

    @property
    def changed(self):
        return (self.original > 0) != (self.fixed > 0)


def catalog(voter, data, archived, fixed, panel, order, norm):
    """Enumerate the frozen first trajectory, whose answer orientation is zero."""
    patches, cases = {}, []

    def snapshot(u, student=None):
        # Keep only immutable arrays. Student.learn rebinds its state after the last vote.
        arrays = dict(u=u)
        if student is not None:
            arrays.update(bank=student.bank, state=student.state)
        return patches.setdefault(seal.digest(arrays), Patch(**arrays))

    def add(tag, role, step, patch, saved, task=None):
        if task is None:
            probes = [physical.panel_probe(p, panel) for p in (archived, fixed)]
            slots = [(k, 0) for k in panel]
        else:
            probes = [archived[task], fixed[task]]
            slots = [(task, k) for k in range(len(physical.ROWS))]
        margins = []
        for p in probes:
            values = scale_check.patched_margin(voter, p, patch.u, patch.policy)
            raw = p.r @ voter.machine.d + p.z @ patch.u
            if not np.isfinite(values).all() or not np.array_equal(values > 0, raw > 0):
                raise ArithmeticError("Normalized and registered decisions differ")
            margins.append(values)
        if saved is not None and not np.array_equal(margins[0] > 0, saved):
            raise ValueError("Original features do not reproduce the frozen answers")
        for j, (key, slot) in enumerate(slots):
            cases.append(
                Case(
                    tag,
                    role,
                    step,
                    key,
                    slot,
                    patch,
                    None if saved is None else int(saved[j]),
                    float(margins[0][j]),
                    float(margins[1][j]),
                )
            )

    for tag in physical.TAGS:
        idx = plan.TRAJECTORIES.index(tag)
        rows, old = data["decisions"][idx], data["old"][idx]
        weights = data[tag + "_weights"]
        student = teacher.Student(voter, 0.01 * norm) if tag == "student" else None
        parent = np.zeros(voter.machine.weight.shape[1])
        for t, key in enumerate(order):
            before, candidate = weights[t]
            if not np.array_equal(before, parent):
                raise ValueError("Inconsistent parent history")
            if student is not None:
                student.state = data["policy_weights"][t]
            current = snapshot(before, student)
            if t in plan.CHECKS:
                answers = data["panel"][idx, plan.CHECKS.index(t), :, physical.ROWS[0]]
                add(tag, "panel", t, current, answers)
            add(tag, "parent", t, current, old[0, t, physical.ROWS], key)
            # A rejected student proposal has no stored answer. Keep it separate.
            saved = old[1, t, physical.ROWS] if rows[t, 1] != stream.KEEP else None
            if tag == "checked":
                saved = data["alternatives"][t, 1, plan.STUDY.index(key), physical.ROWS]
            add(tag, "candidate", t, snapshot(candidate, student), saved, key)
            if rows[t, 1] == stream.SHARE:
                parent = candidate
        if student is not None:
            # The trace contains states before each vote, so reconstruct the last update.
            student.choose(weights[-1, 0], stream.Report(*map(int, rows[-1, 2:6])).scores())
            student.learn(stream.Report(*map(int, rows[-1, 6:])).scores())
        final = snapshot(parent, student)
        add(tag, "panel", len(order), final, data["panel"][idx, -1, :, physical.ROWS[0]])
        for t, key in enumerate(order):
            patch = snapshot(weights[t, 1]) if rows[t, 1] == stream.FORK else final
            add(tag, "return", t, patch, old[2, t, physical.ROWS], key)
    if len({c.identity for c in cases}) != len(cases):
        raise ValueError("Duplicate comparison")
    return cases


def sample(cases, all_rows=False):
    """One nearest unchanged control per shift without replacement, one per quiet group."""
    if all_rows:
        return list(cases)
    groups = defaultdict(list)
    for c in cases:
        groups[c.tag, c.role, c.saved is not None, c.step if c.role == "panel" else None].append(c)
    selected = set()
    for group in groups.values():
        shifts = [c for c in group if c.changed]
        controls = [c for c in group if not c.changed]
        selected.update(shifts)
        for target in shifts or group[:1]:
            if not controls:
                break
            nearest = min(
                controls,
                key=lambda c: (
                    c.task != target.task,
                    abs(c.step - target.step),
                    abs(c.slot - target.slot),
                    c.identity,
                ),
            )
            selected.add(nearest)
            controls.remove(nearest)
    return [c for c in cases if c in selected]


def measure(m, prompts):
    """Read actual logits and independently check the last projection's inputs."""
    inputs = []

    def keep(module, args):
        inputs.append(args[0][:, -1, :].detach().float().cpu().numpy())

    handle = m.core.layers[-1].mlp.down_proj.register_forward_pre_hook(keep)
    try:
        logits = physical.forward(m, prompts, m.outputs)
    finally:
        handle.remove()
    if len(inputs) != 1 or logits.shape != (len(prompts), 2) or not np.isfinite(logits).all():
        raise ArithmeticError("Invalid physical forward pass")
    return logits[:, 1] - logits[:, 0], inputs[0]


def replay(voter, cases, layouts, probes):
    """Share a full forward pass only for identical parameters and identical prompt tuples."""
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.patch].append(case)
    log = dict(installs=0, restores=0, changed_installs=0, max_changed_weights=0)
    m = voter.machine
    results = {}
    for layout in ("original", "fixed"):
        results[layout] = {}
        log[layout + "_batches"] = 0
    for i, (patch, rows) in enumerate(grouped.items(), 1):
        with physical.installed(voter, patch.u, patch.policy, log):
            for name, layout, features in zip(results, layouts, probes, strict=True):
                batches = defaultdict(list)
                for c in rows:
                    pos = layout[c.task, c.slot]
                    if pos.prompts[pos.row] != features[c.task].prompts[c.slot]:
                        raise ValueError("Incorrect companion batch")
                    batches[pos.prompts].append((c, pos.row))
                for prompts, targets in batches.items():
                    margins, z = measure(m, prompts)
                    log[name + "_batches"] += 1
                    for c, row in targets:
                        err = physical.difference(z[row], features[c.task].z[c.slot])
                        results[name][c] = (float(margins[row]), err)
        if i % 25 == 0 or i == len(grouped):
            print("Restored", i, "of", len(grouped), "snapshots", log, flush=True)
    if not m.restored() or log["installs"] != log["restores"]:
        raise RuntimeError("Incomplete parameter restoration")
    if any(len(values) != len(cases) for values in results.values()):
        raise ValueError("Incomplete physical comparison")
    return results, log


def counts(cases):
    saved = [c for c in cases if c.saved is not None]
    return dict(
        rows=len(cases),
        saved_rows=len(saved),
        changes=sum(c.changed for c in cases),
        saved_changes=sum(c.changed for c in saved),
    )


def summarize(cases, results):
    out = counts(cases)
    for name, values in results.items():
        out[name] = dict(
            disagreements=sum((values[c][0] > 0) != (getattr(c, name) > 0) for c in cases),
            saved_disagreements=sum(
                (values[c][0] > 0) != c.saved for c in cases if c.saved is not None
            ),
            max_margin_error=max(abs(values[c][0] - getattr(c, name)) for c in cases),
            changed_z_rows=sum(values[c][1] != 0 for c in cases),
            max_z_error=max(values[c][1] for c in cases),
        )
    restored = [
        c
        for c in cases
        if c.changed
        and (results["original"][c][0] > 0) == (c.original > 0)
        and (results["fixed"][c][0] > 0) == (c.fixed > 0)
    ]
    out["changes_reproduced"] = len(restored)
    out["saved_changes_reproduced"] = sum(c.saved is not None for c in restored)
    out["live_changes"] = sum(
        (results["original"][c][0] > 0) != (results["fixed"][c][0] > 0) for c in cases
    )
    return out


def by_role(cases, function):
    groups = defaultdict(list)
    for c in cases:
        groups[c.tag, c.role].append(c)
    out = {}
    for (tag, role), rows in groups.items():
        out.setdefault(tag, {})[role] = function(rows)
    return out


def matches_prior(population, prior):
    """Only aggregates were retained in the earlier report, not individual shift IDs."""
    expected = {}
    for tag in physical.TAGS:
        expected[tag] = {}
        for role, effect in prior["batch_effects"][tag].items():
            answers = prior["policies"][tag]["answers"][role]
            if (
                answers["rows"] != effect["rows"]
                or answers["disagreements"]
                or answers["archived_disagreements"] != answers["replay_disagreements"]
            ):
                return False
            expected[tag][role] = dict(
                rows=effect["rows"],
                saved_rows=answers["archived_rows"],
                changes=effect["disagreements"],
                saved_changes=answers["archived_disagreements"],
            )
    return expected == population


def verify_sources(prior_path):
    from . import large

    prior = json.loads(prior_path.read_bytes())
    model = scale_check.MODEL
    baseline, data = seal.load(model, 0), seal.load(model, physical.KEY)
    stamp = large.fingerprint()
    fold, seed, flip, panel, order = next(plan.runs())
    if (fold, seed, flip) != (0, 0, 0) or any(a["stamp"].item() != stamp for a in (baseline, data)):
        raise ValueError("Unexpected trajectory or changed source")
    seal.verify(data, baseline["controls"][flip, 0], panel, order)
    fields = dict(
        model=model,
        protocol=registration.check(),
        supplement=large.check(),
        source=stamp,
        prediction=seal.digest(data),
        baseline=seal.digest(baseline),
        fold=fold,
        seed=seed,
        flip=flip,
        trajectory=physical.KEY,
        archive_batch=scale.BATCH,
        task_batch=len(physical.ROWS),
        panel_batch=len(panel),
        offsets=list(physical.ROWS),
        checkpoints=list(plan.CHECKS),
        panel_offset=physical.ROWS[0],
        replay_source=capture.sha(Path(physical.__file__)),
        verifier=capture.sha(Path(scale_check.__file__)),
    )
    for key, value in fields.items():
        if prior[key] != value:
            raise ValueError("Different first physical replay input " + key)
    if large.SEAL.exists():
        lock = json.loads(large.SEAL.read_bytes())
        bound = lock["experiments"][model]
        if (
            lock["protocol"] != fields["protocol"]
            or lock["supplement"] != fields["supplement"]
            or bound["source"] != stamp
            or bound["hashes"][0] != fields["baseline"]
            or bound["hashes"][physical.KEY] != fields["prediction"]
        ):
            raise ValueError("Predictions do not match the public commitment")
        fields["commitment"] = capture.sha(large.SEAL)
    fields["prior"] = capture.sha(prior_path)
    fields["prior_verifier"] = fields["verifier"]
    fields["verifier"] = capture.sha(Path(__file__))
    return fields, prior, baseline, data, panel, order


def previous_margin_drift(cases, prior):
    """Check the prior maxima as well as counts, without claiming prior row IDs exist."""
    maxima = by_role(cases, lambda rows: max(abs(c.original - c.fixed) for c in rows))
    return max(
        abs(margin - prior["batch_effects"][tag][role]["max_margin_error"])
        for tag, roles in maxima.items()
        for role, margin in roles.items()
    )


def run(assets, device, all_rows, prior_path, dest):
    if dest.exists():
        raise FileExistsError("Use a fresh layout replay destination")
    source, prior, baseline, data, panel, order = verify_sources(prior_path)
    norm = float(baseline["norm"])
    m = scale.start(assets, device)
    pace.throttle(m)
    if not np.isclose(float(m.weight.double().norm()), norm, rtol=1e-9):
        raise ValueError("Projection norm changed")
    units = tasks.load("inputs")
    archived = physical.probes(scale, m, units, 0)
    layouts = positions(m, units, archived, panel, order)
    voter = decide.Voter(m)
    with m.torch.inference_mode():
        fixed, recapture = scale_check.recapture(m, archived, panel, order)
        cases = catalog(voter, data, archived, fixed, panel, order, norm)
        population = by_role(cases, counts)
        reproduced = matches_prior(population, prior)
        if not reproduced and not all_rows:
            raise ValueError("Earlier change counts differ. Use --all to replay every row.")
        selected = sample(cases, all_rows)
        print("All comparisons", counts(cases), "selected", counts(selected), flush=True)
        results, log = replay(voter, selected, layouts, (archived, fixed))
    total = summarize(selected, results)
    limit = scale_check.LIMITS["absolute_ab_margin"]
    checks = dict(
        prior_counts_match=reproduced,
        all_changes_selected=total["changes"] == counts(cases)["changes"],
        changes_reproduced=total["changes_reproduced"] == total["changes"],
        saved_answers_restored=total["original"]["saved_disagreements"] == 0,
        upstream_inputs_identical=all(total[k]["changed_z_rows"] == 0 for k in results),
        same_layout_answers_match=all(total[k]["disagreements"] == 0 for k in results),
        margins_within_limit=all(total[k]["max_margin_error"] <= limit for k in results),
    )
    report = dict(
        **source,
        device=device,
        torch=str(m.torch.__version__),
        post_hoc=True,
        mode="all" if all_rows else "changes_and_controls",
        population=counts(cases),
        population_by_role=population,
        prior_recapture_stats_identical=recapture == prior["layouts"],
        prior_max_margin_drift=previous_margin_drift(cases, prior),
        saved_change_ids_sha256=tasks.hashed(
            [c.identity for c in cases if c.changed and c.saved is not None]
        ),
        change_ids_sha256=tasks.hashed([c.identity for c in cases if c.changed]),
        selection_ids_sha256=tasks.hashed([c.identity for c in selected]),
        recapture=recapture,
        total=total,
        policies=by_role(selected, lambda x: summarize(x, results)),
        limits=dict(absolute_ab_margin=limit, disagreements=0, changed_z_rows=0),
        physical=log,
        restored=m.restored(),
        checks=checks,
    )
    if not report["restored"] or verify_sources(prior_path)[0] != source:
        raise RuntimeError("Incomplete replay or changed source")
    payload = tasks.serialize(report)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(payload)
    print("Recorded", dest, total, checks, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cuda",), default="cuda")
    cli.add_argument("--all", action="store_true", help="Replay the entire first physical sample")
    cli.add_argument("--prior", type=Path, default=plan.OUTPUT / "large-physical.json")
    cli.add_argument("--out", type=Path, default=plan.OUTPUT / "layout.json")
    args = cli.parse_args()
    run(args.assets, args.device, args.all, args.prior, args.out)
