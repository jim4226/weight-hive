"""Paired evaluation of an identical change at write time or at call time.

No tokenizer, model or private features required for replay.
"""

import numpy as np

DRAWS, SEED = 10_000, 510414
TARGETS = 96
PRIMARY = ("chosen", "fixed")
PAIRS = (
    PRIMARY,
    ("chosen", "leave"),
    ("chosen", "write"),
    ("chosen", "tuned"),
    ("chosen", "random"),
    ("chosen", "known"),
    ("chosen", "lexical"),
    ("chosen", "activation"),
    ("chosen", "probe"),
    ("chosen", "ridge"),
    ("chosen", "full"),
    ("known", "write"),
    ("known", "leave"),
    ("tuned", "leave"),
    ("probe", "write"),
    ("probe", "activation"),
    ("text", "leave"),
    ("lookup", "text"),
    ("lookup", "chosen"),
    ("text_gate", "text"),
    ("text_gate", "lookup"),
    ("text_gate", "chosen"),
    ("text_known", "text_gate"),
    ("cache_all", "leave"),
    ("cache", "chosen"),
    ("cache", "cache_all"),
    ("adaptive_all", "cache_all"),
    ("adaptive", "adaptive_all"),
    ("adaptive", "cache"),
    ("combined", "adaptive"),
    ("combined", "chosen"),
    ("combined_all", "adaptive_all"),
    ("combined", "combined_all"),
    ("text_gate", "combined"),
)
KEY = "w0.01"
RULES = ("lexical", "activation", "probe", "ridge", "full", "chosen")


def public_record(owner, predicted, scores):
    """Only block totals and threshold decisions leave the evaluation process."""
    rows = []
    for i, enrolled in enumerate(owner):
        measures = {
            name: [float(value[i, 0]), *(int(v) for v in value[i, 1:])]
            for name, value in scores.items()
        }
        votes = {name: bool(predicted["weights"][name][i]) for name in RULES}
        votes["text_gate"] = bool(predicted["text"]["chosen"][i])
        rows.append(dict(returning=bool(enrolled), votes=votes, scores=measures))
    return rows


def stack(groups, plan):
    if not all(len(pair) == 4 and sum(q["returning"] for q in pair) == 2 for pair in groups):
        raise ValueError("Pairs need two requests of each type")
    calls = {
        k: np.array([[q["votes"][k] for q in p] for p in groups]) for k in (*RULES, "text_gate")
    }
    owner = np.array([[q["returning"] for q in p] for p in groups], dtype=bool)
    scores = {
        k: np.array([[q["scores"][k] for q in p] for p in groups], dtype=np.float64)
        for k in groups[0][0]["scores"]
    }
    if not all(np.isfinite(a).all() and a.shape == (*owner.shape, 4) for a in scores.values()):
        raise ValueError("Missing query metrics")
    for k in ("leave", "write"):
        calls[k] = np.full_like(owner, k == "write")
    if not np.array_equal(calls["chosen"], calls[plan["decisions"]["weights"]["chosen"]]):
        raise ValueError("Changed blind rule")
    calls["known"] = owner
    calls["fixed"] = calls[plan["decisions"]["weights"]["fixed"]]
    base = scores["leave"]

    def apply(target, mask):
        return np.where(mask[..., None], scores[target], base)

    methods = {k: apply(KEY, mask) for k, mask in calls.items() if k != "text_gate"}
    methods["tuned"] = scores[plan["tuned"]]
    # An independent random subset with the observed total number of calls has
    # this conditional expected score. Recompute its rate within bootstrap draws.
    methods["random"] = base + calls["chosen"].mean() * (scores[KEY] - base)
    for target in ("cache", "adaptive", "combined"):
        methods[target + "_all"] = scores[target]
        methods[target] = apply(target, calls["chosen"])
    methods["text"] = scores["text"]
    methods["text_gate"] = apply("text", calls["text_gate"])
    methods["text_known"] = apply("text", owner)
    methods["lookup"] = apply("text", calls["chosen"])
    return methods, calls, owner


def average(a, mask=None):
    raw = a.reshape(-1, 4) if mask is None else a[mask]
    n = raw.shape[0] * TARGETS
    v = raw.sum(axis=0)
    return dict(
        nats=float(v[0] / n),
        accuracy=float(v[1] / n),
        correct=float(v[1]),
        repaired=float(v[2]),
        broken=float(v[3]),
    )


def usefulness(base, edit, mask, owner):
    opportunity = (base[..., 0] - edit[..., 0]) / TARGETS
    win, loss = opportunity > 0, opportunity < 0
    return dict(
        calls=int(mask.sum()),
        returning_calls=int((mask & owner).sum()),
        other_calls=int((mask & ~owner).sum()),
        helped=int((mask & win).sum()),
        harmed=int((mask & loss).sum()),
        tied=int((mask & ~(loss | win)).sum()),
        missed=int((~mask & win).sum()),
        avoided=int((~mask & loss).sum()),
        gains=float(opportunity[mask & win].sum() / mask.size),
        costs=float(-opportunity[mask & loss].sum() / mask.size),
        missed_gains=float(opportunity[~mask & win].sum() / mask.size),
        avoided_costs=float(-opportunity[~mask & loss].sum() / mask.size),
    )


def estimate(boot, gain):
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(gain=float(gain), low=float(low), high=float(high))


def crossover(ret, novel):
    # Expected gain = p*ret + (1-p)*novel under constant subgroup performance.
    if ret == novel or min(ret, novel) > 0 or max(ret, novel) < 0:
        return None
    return float(novel / (novel - ret))


def report(groups, plan, *, draws=DRAWS, seed=SEED):
    n = len(groups)
    if n < 2 or draws < 2:
        raise ValueError("Need independent pairs and resamples")
    methods, calls, owner = stack(groups, plan)
    summaries = {
        k: dict(overall=average(a), returning=average(a, owner), unfamiliar=average(a, ~owner))
        for k, a in methods.items()
    }
    useful = {
        k: usefulness(
            methods["leave"], methods["text" if k == "text_gate" else "write"], mask, owner
        )
        for k, mask in calls.items()
    }
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, n, size=(draws, n)) + n * np.arange(draws)[:, None]
    w = np.bincount(ids.ravel(), minlength=draws * n).reshape(draws, n) / n
    samples = {k: w @ (a[:, :, :2].mean(axis=1) / TARGETS) for k, a in methods.items()}
    chance = w @ calls["chosen"].mean(axis=1)
    samples["random"] = samples["leave"] + chance[:, None] * (samples["write"] - samples["leave"])
    comparisons = {}
    for a, b in PAIRS:
        x = summaries[a]
        y = summaries[b]
        values = (samples[a] - samples[b]) * np.array([-1.0, 1.0])

        def diff(t):
            return y[t]["nats"] - x[t]["nats"]

        ret, novel = diff("returning"), diff("unfamiliar")
        # For random, the break-even must allow its rate to vary with prevalence.
        cross = None if "random" in (a, b) else crossover(ret, novel)
        comparisons[a + "_over_" + b] = dict(
            nats=estimate(values[:, 0], diff("overall")),
            accuracy=estimate(values[:, 1], x["overall"]["accuracy"] - y["overall"]["accuracy"]),
            returning=float(ret),
            unfamiliar=float(novel),
            break_even=cross,
        )
    return dict(
        pairs=n,
        requests=4 * n,
        targets=TARGETS * 4 * n,
        draws=draws,
        seed=seed,
        methods=summaries,
        use=useful,
        comparisons=comparisons,
    )
