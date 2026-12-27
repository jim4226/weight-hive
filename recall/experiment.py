"""One cached writer delta, one delayed reading per device. CPU only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from transfer import experiment as t  # Reuses the two-thread CPU setup.
from micro import child
import numpy as np

SEEDS = (151, 157, 163, 167, 173)
METHODS = ("single", "reset", "recall", "slope", "slope_recall")
GRID = t.ex.QUERY.tolist()


class Policy:
    """No clock, stream identifier, device ID, raw example cache or boundary signal."""

    def __init__(self, original, method):
        if method not in METHODS:
            raise ValueError("unknown policy")
        self.writer = t.Writer(original, "slope" if method.startswith("slope") else "persistent")
        self.cache = method in ("recall", "slope_recall")
        self.initial = self.writer.weight.clone() if self.cache or method == "reset" else None
        self.saved = None
        self.gains = {}

    def issue(self, anchors):
        """Only current is delivered. Shadow children use the same pre-check information."""
        offers = {"current": self.writer.emit(anchors)}
        if self.initial is not None:
            live = self.writer.weight
            outgoing = live.clone()
            try:
                live.copy_(self.initial)
                offers["original"] = self.writer.emit(anchors)
                if self.saved is not None:
                    live.add_(self.saved)
                    offers["saved"] = self.writer.emit(anchors)
            finally:
                live.copy_(outgoing)
        return offers

    def observe(self, anchors, offers, x, measured):
        """Select the state for future births. Update only that state, exactly once."""
        err = {k: measured - child.predict(p, [x])[0] for k, p in offers.items()}
        chosen, best = "current", 0.020
        for key in ("original", "saved"):
            if key in err:
                gain = 0.8 * self.gains.get(key, 0.0) + err["current"]**2 - err[key]**2
                self.gains[key] = max(0.0, gain)
                if gain > best:
                    chosen, best = key, gain
        if chosen != "current":
            w = self.writer.weight
            outgoing = w - self.initial if self.cache else None
            w.copy_(self.initial if chosen == "original" else self.initial + self.saved)
            self.saved = outgoing
            self.gains.clear()
        self.writer.learn(anchors, x, err[chosen])
        return chosen


def schedule(rng):
    first = int(rng.choice([-1, 1]))
    lengths = np.r_[rng.integers(80, 129, 2), rng.integers(8, 25, 6)]
    signs = np.repeat(first * (-1)**np.arange(8), lengths)
    starts = np.cumsum(lengths)[1:-1]
    stable = signs.copy()
    stable[starts[0]:] = -first
    return signs, stable, starts


def play(original, signs, rng):
    """Only this evaluator sees operating regimes or full query curves."""
    policies = {k: Policy(original, k) for k in METHODS}
    trace = {k: [] for k in METHODS}
    for sign in signs:
        anchors, c = t.device(rng)
        issued = {k: policy.issue(anchors) for k, policy in policies.items()}
        truth = t.operating(c, t.ex.QUERY, sign)
        scores = {k: np.sqrt(np.mean((truth - child.predict(p["current"], GRID))**2))
                  for k, p in issued.items()}
        # Scores are final before the learner gets the one operating measurement.
        x = float(rng.choice([-0.9, 0.9]))
        measured = float(t.operating(c, np.array([x]), sign)[0])
        for k, policy in policies.items():
            choice = policy.observe(anchors, issued[k], x, measured)
            trace[k].append((scores[k], choice != "current", choice == "saved", len(issued[k])-1))
    return {k: np.asarray(v) for k, v in trace.items()}


def episode(original, seed):
    clock, devices = seed.spawn(2)
    signs, stable, starts = schedule(np.random.default_rng(clock))
    recurrent = play(original, signs, np.random.default_rng(devices))
    counterfactual = play(original, stable, np.random.default_rng(devices))
    first = starts[0]
    early = starts[:, None] + np.arange(8)
    results = {}
    for key in METHODS:
        a, b = recurrent[key], counterfactual[key]
        np.testing.assert_array_equal(a[:first], b[:first])
        scores = a[early, 0]
        returns, unchanged = a[first:], b[first:]
        results[key] = {
            "first_eight": scores.mean(), "first": scores[:, 0].mean(),
            "two_to_eight": scores[:, 1:].mean(), "all_returns": returns[:, 0].mean(),
            "stable": unchanged[:, 0].mean(),
            "stable_switches_per_100": 100 * unchanged[:, 1].mean(),
            "stable_recalls_per_100": 100 * unchanged[:, 2].mean(),
            "extra_children_per_return_birth": returns[:, 3].mean(),
            "returns_recalled_early": int(a[early[:, :7], 2].any(axis=1).sum()),
            "stable_switches": int(unchanged[:, 1].sum()),
            "stable_recalls": int(unchanged[:, 2].sum()),
            "warm_slots": int(a[first, 3] == 2),
        }
    return int(len(signs) - first), results


def run(seed):
    train, *episodes = np.random.SeedSequence(seed).spawn(5)
    original = t.ex.train(seed, np.random.default_rng(train))
    original.zero_grad(set_to_none=True)
    sizes, runs = zip(*(episode(original, s) for s in episodes))
    totals = {"returns_recalled_early", "stable_switches", "stable_recalls", "warm_slots"}
    methods = {}
    for key in METHODS:
        methods[key] = {}
        for metric in runs[0][key]:
            values = [r[key][metric] for r in runs]
            methods[key][metric] = sum(values) if metric in totals else float(np.mean(values))
    return {"seed": seed, "return_devices": sum(sizes), "methods": methods}


def summarize(runs):
    if tuple(r["seed"] for r in runs) != SEEDS:
        raise ValueError("Expected five prespecified seeds")
    paired = {}
    for control in METHODS:
        if control == "recall":
            continue
        row = {}
        for metric in ("first_eight", "first", "two_to_eight", "all_returns", "stable"):
            diffs = [r["methods"]["recall"][metric] - r["methods"][control][metric] for r in runs]
            mean = float(np.mean(diffs))
            half = float(2.776445 * np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
            row[metric] = dict(mean=mean, lo=mean-half, hi=mean+half,
                               lower_seeds=sum(d < 0 for d in diffs))
        p = row["first_eight"]
        row["early_threshold"] = p["mean"] <= -0.002 and p["lower_seeds"] >= 4
        paired[control] = row
    useful = (paired["single"]["early_threshold"] and paired["reset"]["early_threshold"]
              and paired["single"]["stable"]["mean"] <= 0.002)
    return dict(useful=useful, recall_minus=paired, runs=runs,
                python=sys.version.split()[0], numpy=np.__version__, torch=str(t.torch.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="New output file, otherwise print results.")
    args = cli.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError("Choose a fresh results file")
    summary = summarize([run(s) for s in SEEDS])
    result = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            print(result, file=f)
    else:
        print(result)
