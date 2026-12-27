"""Give one weight change to its owner or to everyone. See placement.md."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hive.intent_data import digest
from scope.study import write_new
from . import capture, data, model, outcomes, study

ACTIONS = ("leave", "call", "write")
COMPARISONS = (
    ("choose", "single"),
    ("choose", "leave"),
    ("choose", "call"),
    ("choose", "write"),
    ("call", "write"),
    ("write", "leave"),
    ("call", "leave"),
)


@dataclass(frozen=True)
class Effects:
    base: np.ndarray
    diff: np.ndarray
    owner: np.ndarray
    cluster: np.ndarray

    @classmethod
    def from_labels(cls, base, winners, owner, answer, cluster):
        base, winners, owner, answer, cluster = map(
            np.asarray, (base, winners, owner, answer, cluster)
        )
        n = len(base)
        if (
            not n
            or any(x.shape != (n,) for x in (base, owner, answer, cluster))
            or winners.ndim != 2
            or len(winners) != n
            or winners.shape[1] < 2
            or any(
                x.dtype.kind not in "iu" or x.min() < 0
                for x in (base, winners, owner, answer, cluster)
            )
            or not np.array_equal(np.unique(owner), np.arange(winners.shape[1]))
            or not np.array_equal(np.unique(cluster), np.arange(len(np.unique(cluster))))
        ):
            raise ValueError("Need assigned predictions, owners and dense clusters")
        good = base == answer
        delta = (winners == answer[:, None]).astype(np.int32) - good[:, None]
        return cls(good, delta, owner.astype(int), cluster.astype(int))

    @property
    def own(self):
        return self.diff[np.arange(len(self.owner)), self.owner]

    @property
    def scale(self):
        return 8 * (self.diff.shape[1] - 1)

    def choice(self):
        m = self.diff.shape[1]
        own = np.zeros(m, np.int64)
        np.add.at(own, self.owner, self.own)
        # Multiply expected counts by 8*(m-1) to keep ties exact.
        call = 3 * (m - 1) * own
        write = 4 * ((m - 1) * own + self.diff.sum(0) - own)
        space = np.vstack([np.zeros_like(own), call, write])
        return space.argmax(0), int(space.sum(1).argmax())

    def apply(self, rule):
        m = self.diff.shape[1]
        action = np.broadcast_to(rule, (m,))
        if action.dtype.kind not in "iu" or action.min() < 0 or action.max() > 2:
            raise ValueError("Invalid policy")
        live = action[self.owner]
        others = self.diff[:, action == 2].sum(1) - self.own * (live == 2)
        target = np.where(live == 2, 4, np.where(live == 1, 3, 0))
        gain = (m - 1) * self.own * target + 4 * others
        return gain, live == 1

    def counts(self):
        own = self.own
        fixed, broken = int((own > 0).sum()), int((own < 0).sum())
        return dict(
            rows=len(own),
            groups=self.diff.shape[1],
            clusters=int(self.cluster.max()) + 1,
            initial=int(self.base.sum()),
            own=dict(fixed=fixed, broken=broken),
            others=dict(
                fixed=int((self.diff > 0).sum()) - fixed,
                broken=int((self.diff < 0).sum()) - broken,
            ),
        )


def describe(choice):
    action, one = choice
    return dict(
        counts={label: int((action == i).sum()) for i, label in enumerate(ACTIONS)},
        single=ACTIONS[one],
        assignments=sha256(action.astype("u1").tobytes()).hexdigest(),
    )


def summary(rows, choice, *, inference=False, draws=outcomes.DRAWS):
    metrics = rows.counts()
    n, m = metrics["rows"], metrics["groups"]
    programs = dict(leave=0, call=1, write=2, single=choice[1], choose=choice[0])
    metrics["programs"] = {}
    gain = {}
    sizes = np.bincount(rows.cluster)
    for name, rule in programs.items():
        d, use = rows.apply(rule)
        gain[name] = outcomes.count_by(d, rows.cluster, len(sizes))
        metrics["programs"][name] = dict(
            net_scaled=int(d.sum()),
            active=int(use.sum()),
            accuracy=float(rows.base.mean() + d.mean() / rows.scale),
            call_rate=float(use.mean() * 3 / 8),
        )
    if inference:
        matched = rows.own
        other = rows.diff.sum(1) - matched
        cluster_diffs = [gain[a] - gain[b] for a, b in COMPARISONS]
        cluster_diffs.extend(
            [
                outcomes.count_by(4 * (m - 1) * matched, rows.cluster, len(sizes)),
                outcomes.count_by(4 * other, rows.cluster, len(sizes)),
            ]
        )
        delta = np.column_stack(cluster_diffs)
        # All primary programs lie between -7/8 and +7/8 gain per row.
        # Scale by two so even the difference of two programs is admitted.
        bounds = outcomes.clustered(delta, 2 * sizes * rows.scale, draws=draws) * 2
        names = [a + "_minus_" + b for a, b in COMPARISONS] + ["matching", "unrelated"]
        results = {}
        for j, name in enumerate(names):
            f = 2 if name in ("matching", "unrelated") else 1
            results[name] = dict(
                gain=float(f * delta[:, j].sum() / (rows.scale * n)),
                low=float(f * bounds[0, j]),
                high=float(f * bounds[1, j]),
            )
        metrics["intervals"] = results
        metrics["target_met"] = results["choose_minus_single"]["low"] > 0
        metrics["draws"] = draws
        metrics["seed"] = outcomes.SEED
    return metrics


def map_scores(blind, selected, coefficients, offsets, weights):
    """Check every rank-one candidate using its two physical factors, at the final block."""
    left = offsets @ np.linalg.pinv(weights, rcond=1e-10)
    projection = selected @ coefficients
    if not np.isfinite(projection).all() or not np.isfinite(left).all():
        raise ValueError("Nonfinite patch")
    winners = np.empty((len(blind), len(offsets)), dtype=int)
    biggest = 0.0
    for i, b in enumerate(offsets):
        # (selected @ coefficients[:,None]) @ left[i][None,:] is the residual
        # change. Multiply in that order here to check the actual readout.
        physical = blind + np.outer(projection, left[i]) @ weights
        target = blind + projection[:, None] * b
        gap = physical - target
        err = float(np.max(np.abs(gap - gap.mean(1, keepdims=True))))
        winners[:, i] = target.argmax(1)
        if (
            not np.isfinite(err)
            or err > 1e-7
            or not np.array_equal(winners[:, i], physical.argmax(1))
        ):
            raise ArithmeticError("Lift changed the predicted label or relative scores")
        biggest = max(biggest, err)
    return winners, dict(
        lift_error=biggest,
        scale_min=float(projection.min()),
        scale_max=float(projection.max()),
        scale_mean=float(projection.mean()),
        negative=int((projection < 0).sum()),
    )


def reader_inputs(args, lock, split):
    labels, m, parts = data.load(args.root)
    record, state = study.validate_lock(args.lock, args.cache, parts)
    if lock != digest(args.lock):
        raise ValueError("Unexpected selection record")
    enc = model.Encoding.restore(state)
    co = enc.coords
    coefficients = co.direction / co.factors
    raw, _ = capture.read(args.cache, "fit", parts["fit"])
    normal = float((raw["z"][:, co.slots] @ coefficients).mean())
    del raw
    if not np.isfinite(normal) or normal <= 1e-8:
        raise ArithmeticError("Unstable mean projection")
    raw, signature = capture.read(args.cache, split, parts[split])
    x, z = enc.features(raw)
    shared = model.classify(x, state["initial"])
    if record["installed"]:
        shared += z @ state["patch"]
    w = state["initial"][: len(co.center)] / (np.sqrt(2) * co.scale[:, None])
    winners, numerical = map_scores(
        shared, raw["z"][:, co.slots].astype(float), coefficients / normal, state["main_bias"], w
    )
    target = model.ratings(parts[split], m, len(labels))
    r = target.row
    rows = Effects.from_labels(shared.argmax(1)[r], winners[r], target.reader, target.y, r)
    return rows, dict(**numerical, features=signature)


def code():
    files = ("placement.md", "placement.py", "speech_adapter.py")
    return {k: digest(Path(__file__).with_name(k)) for k in files}


def run(args):
    from .speech_adapter import batches

    if args.out.exists():
        raise FileExistsError("Use a separate output file")
    lock = digest(args.lock)
    speech = iter(batches())
    check = Effects.from_labels(*next(speech))
    tune, calibration = reader_inputs(args, lock, "tune")
    choices = dict(banking=check.choice(), readers=tune.choice())
    plan = dict(
        lock=lock,
        source=code(),
        shape=calibration,
        validation={
            key: dict(actions=describe(choices[key]), scores=summary(value, choices[key]))
            for key, value in [("banking", check), ("readers", tune)]
        },
    )
    if args.stage == "freeze":
        study.check_before_selection(args.cache)
        result = plan
    else:
        if plan != json.loads(args.plan.read_bytes()):
            raise ValueError("Frozen decisions differ")
        reader, numerical = reader_inputs(args, lock, "test")
        banking = Effects.from_labels(*next(speech))
        result = dict(
            plan=digest(args.plan),
            shape=numerical,
            banking=summary(banking, choices["banking"], inference=True),
            readers=summary(reader, choices["readers"], inference=True),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    cli = study.parser()
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--plan", type=Path, default=Path("results/reader/placement_lock.json"))
    run(cli.parse_args())
