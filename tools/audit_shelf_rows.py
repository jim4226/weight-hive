"""Audit one anonymous six-document experiment using only Python's standard library.

The archive exposes validation similarities but only the resulting test route
bits. Check test route consistency and the owner multiset, without replaying
NumPy's permutation, model features, token predictions or physical writes.
"""

from collections import Counter
import math

BITS = (1, 2, 4, 8)
MASKS = range(-1, 16)
SIMPLE = (-1, 0, 15)
REQUESTS, WIDTH = 12, 96
DELTA_BYTES = 4 * 192 * (4864 + 896) * 4
# Allow small numerical changes in a 96-token sum computed at another batch size.
BATCH_NATS = 0.02


def require(ok, where):
    if not ok:
        raise ValueError(where)


def fields(value, names, where):
    require(type(value) is dict and set(value) == set(names.split()), where + " fields")


def vector(value, n, where):
    require(type(value) is list and len(value) == n, where + " length")
    return value


def integer(value, allowed, where):
    require(type(value) is int and value in allowed, where)
    return value


def real(value, where, low=0, high=math.inf):
    require(type(value) in (float, int) and low <= value <= high and math.isfinite(value), where)
    return float(value)


def bits(values, n, where, *, allow_zero=True):
    possible = (0, *BITS) if allow_zero else BITS
    return [integer(v, possible, where) for v in vector(values, n, where)]


def best(scores, choices=MASKS):
    return min(choices, key=lambda m: (scores[m + 1], bin(max(0, m)).count("1"), m))


def subset(mask, route):
    return 0 if mask == -1 else mask | route


def validation(block, cutoff):
    fields(block, "loss similarity plan", "Validation")
    plan = block["plan"]
    fields(
        plan, "known_routes hidden_routes known_scores hidden_scores scores chosen simple", "Plan"
    )
    losses = vector(block["loss"], 4, "Validation losses")
    similarity = vector(block["similarity"], 4, "Validation similarities")
    for j in range(4):
        for loss in vector(losses[j], 16, "Validation subsets"):
            real(loss, "Validation nats")
        for sim in vector(similarity[j], 4, "Validation candidates"):
            real(sim, "Activation cosine", -1, 1)

    means = {}
    for mode in ("known", "hidden"):
        routes = bits(plan[mode + "_routes"], 4, mode + " routes")
        total = [0.0] * 17
        for j, sims in enumerate(similarity):
            hidden = BITS[j] if mode == "hidden" else 0
            candidates = [k for k in range(4) if BITS[k] != hidden]
            winner = max(candidates, key=lambda k: sims[k])
            route = BITS[winner] if sims[winner] >= cutoff else 0
            require(routes[j] == route, mode + " prefix decision")
            for mask in MASKS:
                active = subset(mask, route) & ~hidden
                total[mask + 1] += losses[j][active]
        means[mode + "_scores"] = [x / 4 for x in total]
    scores = means["scores"] = [
        (2 * a + b) / 3 for a, b in zip(means["known_scores"], means["hidden_scores"])
    ]
    for key, expected in means.items():
        for actual, value in zip(vector(plan[key], 17, key), expected):
            require(abs(real(actual, key) - value) <= 1e-10, key + " mismatch")
    for key, options in (("chosen", MASKS), ("simple", SIMPLE)):
        require(integer(plan[key], options, key) == best(scores, options), key + " placement")
    return scores


def decisions(paths, scores, routed, weights):
    fields(paths, "chosen simple online simple_online reactive", "Decisions")
    for name, path in paths.items():
        vector(path, REQUESTS, name)
    total = [4 * score for score in scores]
    previous = scores
    for i, route in enumerate(routed):
        for name, costs in (
            ("chosen", scores),
            ("simple", scores),
            ("online", total),
            ("simple_online", total),
            ("reactive", previous),
        ):
            permitted = SIMPLE if name.startswith("simple") else MASKS
            action = integer(paths[name][i], permitted, name)
            require(action == best(costs, permitted), f"{name} decision at request {i}")
        # The current suffix cannot affect any of the decisions above.
        previous = [weights[i][subset(m, route)][0] / WIDTH for m in MASKS]
        total = [a + b for a, b in zip(total, previous)]


def quality(nats, hits, n):
    real(nats, "Negative or nonfinite sum loss")
    integer(hits, range(n + 1), "Invalid correct count")
    # A wrong prediction puts at most half the probability on the target.
    require(nats + 1e-6 * n >= (n - hits) * math.log(2), "Loss incompatible with mistakes")


def cell(record, base=None, *, unchanged=False):
    loss, hits, fixed, spoiled = vector(record, 4, "Metric cell")
    quality(loss, hits, WIDTH)
    baseline = hits if base is None else base[1]
    integer(fixed, range(WIDTH - baseline + 1), "Invalid repairs")
    integer(spoiled, range(baseline + 1), "Invalid regressions")
    require(hits == baseline + fixed - spoiled, "Incorrect repair arithmetic")
    if unchanged:
        require(fixed == spoiled == 0, "Unexpected change to baseline winners")
        if base is not None:
            require(abs(loss - base[0]) <= BATCH_NATS, "Baseline losses disagree")


def tables(row):
    for name in ("weights", "text", "hybrid"):
        vector(row[name], REQUESTS, name)
    for i in range(REQUESTS):
        weights = vector(row["weights"][i], 16, "Weight alternatives")
        text = vector(row["text"][i], 5, "Text alternatives")
        base = weights[0]
        cell(base, unchanged=True)
        cell(text[0], base, unchanged=True)
        for alternative in weights[1:] + text[1:]:
            cell(alternative, base)
        cell(row["hybrid"][i], text[0], unchanged=row["preview"][i] == 0)


def physical(row):
    live = row["live"]
    fields(live, "chosen write tools", "Physical check")
    keys = "mask targets calls nll_sum correct winner_disagreements max_abs_loss restored"
    targets = REQUESTS * WIDTH
    seen = {}
    chosen = row["validation"]["plan"]["chosen"]
    for name, mask in (("chosen", chosen), ("write", 15), ("tools", 0)):
        record = live[name]
        extra = " effective_tools max_abs_effect_error" if name == "tools" else ""
        fields(record, keys + extra, name)
        if name == "tools":
            integer(record["effective_tools"], range(5), "Effective updates")
            real(record["max_abs_effect_error"], "Nonfinite tool discrepancy")
        integer(record["mask"], (mask,), name + " installed mask")
        integer(record["targets"], (targets,), name + " target count")
        require(record["restored"] is True, "Physical projection was not restored")
        calls = sum(mask >= 0 and bit != 0 and not (bit & mask) for bit in row["routed"])
        integer(record["calls"], (calls,), name + " specialist calls")
        quality(record["nll_sum"], record["correct"], targets)
        integer(record["winner_disagreements"], range(targets + 1), "Winner discrepancies")
        error = real(record["max_abs_loss"], "Nonfinite physical loss discrepancy")
        expected = sum(
            row["weights"][i][subset(mask, bit)][0] for i, bit in enumerate(row["routed"])
        )
        # The live path can regroup requests for the same tool. Its
        # winner identities can differ from the public counterfactual table.
        require(
            abs(record["nll_sum"] - expected) <= targets * error + REQUESTS * BATCH_NATS,
            "Inconsistent physical loss",
        )
        shared = {key: record[key] for key in keys.split()}
        require(seen.setdefault(mask, shared) == shared, "Repeated physical configuration")


def check(row, cutoff, seed, check_live=False):
    """Validate and return one row. The seed is metadata, with no permutation replay."""
    del seed
    fields(
        row,
        "validation owner routed nearest lexical temporary preview decisions weights text "
        "hybrid live delta_bytes",
        "Experiment",
    )
    scores = validation(row["validation"], real(cutoff, "Cutoff", -1, 1))
    owner = bits(row["owner"], REQUESTS, "Owner")
    require(Counter(owner) == Counter([0] * 4 + list(BITS) * 2), "Owner counts")
    routed = bits(row["routed"], REQUESTS, "Routed")
    nearest = bits(row["nearest"], REQUESTS, "Nearest", allow_zero=False)
    require(all(not r or r == n for r, n in zip(routed, nearest)), "Non-nearest activation route")
    bits(row["lexical"], REQUESTS, "Lexical", allow_zero=False)
    bits(row["preview"], REQUESTS, "Text preview")
    for mask in vector(row["temporary"], REQUESTS, "Temporary masks"):
        integer(mask, range(16), "Invalid temporary subset")
    integer(row["delta_bytes"], (DELTA_BYTES,), "Projection factor bytes")
    tables(row)
    decisions(row["decisions"], scores, routed, row["weights"])
    if check_live:
        physical(row)
    else:
        require(row["live"] is None, "Unexpected physical check")
    return row
