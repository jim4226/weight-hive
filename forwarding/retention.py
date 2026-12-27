"""Project the banking edit away from existing residual readouts and check interference."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hive.intent_data import digest
from scope.capture import load
from scope.data import checked as old_data
from scope.edits import Batch, Coordinates, Head
from scope.fit import WIDTH
from scope.physical import drift
from scope.reuse import features
from scope.study import check_lock, state_file, unpack, write_new

from .learning import apply
from .protection import Constraint
from .rotate import checked, routes
from .speech_study import STATE, inputs

MODES = ("free", "pooled", "registered")
SEED = 73517


def change_counts(a, b, y):
    if not (a.shape == b.shape == y.shape):
        raise ValueError("Unpaired decisions")
    return dict(
        before=int((a == y).sum()),
        after=int((b == y).sum()),
        changed=int((a != b).sum()),
        fixed=int(((a != y) & (b == y)).sum()),
        broken=int(((a == y) & (b != y)).sum()),
    )


def insert(raw, slots, matrix):
    """Transform the last residual without another forward pass."""
    r, z = raw
    return np.asarray(r, dtype=float) + np.asarray(z[:, slots], dtype=float) @ matrix.T, z


def scaled_head(coords, head):
    width = len(coords.scale)
    return head.w[:width] / coords.scale[:, None] / np.sqrt(2)


@dataclass
class Domain:
    rows: list
    coords: Coordinates
    raw: tuple

    @property
    def regions(self):
        return np.array([r.region for r in self.rows])

    @property
    def truth(self):
        return np.array([r.label for r in self.rows])

    def batch(self):
        return Batch(*self.coords.encode(*self.raw), self.regions, None)

    def part(self, idx):
        return Domain([self.rows[i] for i in idx], self.coords, tuple(x[idx] for x in self.raw))

    def with_raw(self, raw):
        return Domain(self.rows, self.coords, raw)


class Testbed:
    """Keep both task readouts frozen throughout the comparison."""

    def __init__(self, a):
        archive = checked(a)
        _, _, p, _, _, c, _ = inputs(a.root, a.cache)
        self.new = Domain(p["hold"], c, load(a.cache, "hold", p["hold"]))
        with np.load(a.cache / STATE, allow_pickle=False) as f:
            self.head = Head(f["head"], f["bias"])
            self.bank = f["updates"]
            selected = routes(archive, f)
            self.plans = {k: selected[k] for k in ("centered", "write")}
        self.rule = check_lock(a.old_cache, a.old_lock)["plans"]["native"]["routing"]["selected"]
        self.model, self.plain, _, _ = unpack(state_file(a.old_cache, "native"))
        _, q = old_data(a.assets)
        original = Coordinates.fit(*load(a.old_cache, "base", q["base"]), width=WIDTH)
        self.old = Domain(q["hold"], original, load(a.old_cache, "hold", q["hold"]))
        fresh = self.head.w / c.scale[:, None]
        cols = [
            scaled_head(original, h)
            for h in (self.plain, self.model.system.model, *self.model.tools)
        ]
        self.constraints = {
            "pooled": Constraint.build(fresh, cols[0]),
            "registered": Constraint.build(fresh, np.hstack(cols)),
        }

    def patch(self, placement, mode, locale=None):
        plan = self.plans[placement]
        update = self.bank[plan == 1].sum(0)
        if locale is not None and plan[locale] == 2:
            update += self.bank[locale]
        delta = self.new.coords.raw_delta(self.head.w, update)
        if mode == "free":
            return delta
        return self.constraints[mode].preserve(delta)

    def original(self, case):
        batch = case.batch()
        x = features(batch)
        plain = self.plain(x)
        joint = self.model.system.model(x)
        y, calls, lookups, _ = self.model.predict(batch, self.rule)
        return dict(
            pooled=plain.argmax(1),
            routed=y,
            calls=calls,
            lookups=lookups,
            single_logits=plain,
            common_logits=joint,
        )

    def impact(self, case, altered_raw):
        a = self.original(case)
        b = self.original(case.with_raw(altered_raw))
        return dict(
            rows=len(case.rows),
            pooled=change_counts(a["pooled"], b["pooled"], case.truth),
            routed=change_counts(a["routed"], b["routed"], case.truth),
            call_changes=int((a["calls"] != b["calls"]).sum()),
            lookup_changes=int((a["lookups"] != b["lookups"]).sum()),
            pooled_score_shift=drift(a["single_logits"], b["single_logits"]),
            shared_score_shift=drift(a["common_logits"], b["common_logits"]),
        )

    def projected_speech(self, case, placement, mode):
        transformed = np.empty_like(case.raw[0], dtype=float)
        g = case.regions
        for region in np.unique(g):
            mask = g == region
            delta = self.patch(placement, mode, region)
            transformed[mask] = insert(
                tuple(x[mask] for x in case.raw), self.new.coords.slots, delta
            )[0]
        return self.head(case.coords.encode(transformed, case.raw[1])[0])

    def speech_result(self, case, placement, after):
        expected, _ = apply(self.head, self.bank, case.batch(), self.plans[placement])
        return dict(
            rows=len(case.rows),
            max_score_error=drift(expected, after),
            **change_counts(expected.argmax(1), after.argmax(1), case.truth),
        )


def selections(old, new):
    rng = np.random.default_rng(SEED)
    ids = np.array([a.source for a in old.rows])
    selected = rng.choice(np.unique(ids), size=64, replace=False)
    requests = np.concatenate(
        [
            rng.choice(np.flatnonzero(new.regions == g), size=16, replace=False)
            for g in np.unique(new.regions)
        ]
    )
    return old.part(np.flatnonzero(np.isin(ids, selected))), new.part(requests)


def hashes(a):
    return {k: digest(getattr(a, k)) for k in ("lock", "record", "old_lock")}


def calculate(a):
    if a.out.exists():
        raise FileExistsError("Use a new output path")
    env = Testbed(a)
    data = dict(
        inputs=hashes(a),
        ranks={k: c.protected_rank for k, c in env.constraints.items()},
        policies={},
    )
    for placement in env.plans:
        data["policies"][placement] = {}
        original = np.linalg.norm(env.patch(placement, "free"))
        for mode in MODES:
            delta = env.patch(placement, mode)
            impact = env.impact(env.old, insert(env.old.raw, env.new.coords.slots, delta))
            spoken = env.projected_speech(env.new, placement, mode)
            target = env.speech_result(env.new, placement, spoken)
            data["policies"][placement][mode] = dict(
                old=impact, new=target, norm_ratio=float(np.linalg.norm(delta) / original)
            )
            print(placement, mode, impact["pooled"], impact["routed"], target["changed"])
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write_new(a.out, data)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name, value in (
        ("root", "cache/minds"),
        ("assets", "assets"),
        ("cache", "cache/speech"),
        ("old-cache", "cache/scope"),
        ("old-lock", "cache/scope/lock.json"),
        ("lock", "cache/speech/lock.json"),
        ("record", "cache/speech/order.json"),
    ):
        cli.add_argument("--" + name, type=Path, default=Path(value))
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--out", type=Path, default=Path("runs/speech/retention.json"))
    calculate(cli.parse_args())
