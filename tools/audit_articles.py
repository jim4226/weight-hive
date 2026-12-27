"""Check the interrupted-article archive without article text, models or learned parameters."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "articles"
ARCHIVE = {
    "lock.json": "817e9011a24d4ee13c38b73e32c843a3fa7d187dfe0ab355cd424a9bd013142f",
    "summary.json": "85e3e4bc9fa6010241591791b35511ba69c779c2a0e1b4aef3cc3556021bf6f3",
    "physical.json": "404a115348ee6074838805f41f81c253f3a092bb86ad793a0d3ccfcfdbdacbe3",
}
CODE = (
    "source.py design.md source.md protocol.md features.py adapt.py calibrate.py extend.py "
    "signal.py decisions.py fit.py outcome.py study.py physical.py"
)
COLUMNS = (
    "confidence gap entropy cosine gap_cosine mass_first memory_peak memory_entropy "
    "agreement overlap match_peak context residual_length input_length"
)
TAGS = ["leave", "local_center_0.01", "shared_center_0.003"]
PENALTIES = [1000.0, 100.0, 10.0, 1.0, 0.1]
DEV, GROUPS, WIDTH, VOCAB = 12288, 96, 384, 151665
ROWS = GROUPS * 2 * WIDTH
MIN_MASS = 1 / (1 + math.exp(15))
ACTIONS = ("leave", "local", "shared")
METHODS = (
    *ACTIONS,
    "shared_loud",
    "neighbor",
    "race",
    "signal",
    "memory",
    "mixed",
    "tuned_memory",
    "tuned_mixed",
    "retain",
    "retain_edit",
    "retain_memory",
)
PAIRS = {
    "local": "shared leave neighbor shared_loud",
    "shared": "leave",
    "race": "local",
    "signal": "local race",
    "memory": "leave local",
    "mixed": "memory local",
    "tuned_memory": "memory",
    "tuned_mixed": "tuned_memory mixed",
    "retain": "leave tuned_mixed",
    "retain_edit": "retain",
    "retain_memory": "retain",
}
CONTRASTS = {a + "_over_" + b: (a, b) for a, names in PAIRS.items() for b in names.split()}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(row, names, why):
    keys = names.split() if isinstance(names, str) else names
    require(type(row) is dict and set(row) == set(keys), why + " fields")


def same(x, expected, why):
    # Distinguish boolean values, counts, and floating-point measurements.
    require(
        json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True), why
    )


def items(x, n, why):
    require(type(x) is list and len(x) == n, why + " length")
    return x


def count(x, limit, why, minimum=0):
    require(type(x) is int and minimum <= x <= limit, why + " count")
    return x


def real(x, why, lo=0.0, hi=math.inf):
    require(type(x) is float and math.isfinite(x) and lo <= x <= hi, why + " value")
    return x


def close(x, expected, why, tol=2e-12):
    require(abs(real(x, why, -math.inf) - expected) <= tol, why)


def stamp():
    return dict(
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        data="e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
        source_seed=290471,
        features=COLUMNS.split(),
        calibration=64,
        evaluation=384,
        group_size=4,
        files={k: sha256((ROOT / "articles" / k).read_bytes()).hexdigest() for k in CODE.split()},
    )


def check_loss(total, correct, n, why):
    # A miss has probability at most half. A hit has at least 1/vocabulary.
    require(real(total, why) >= (n - correct) * (math.log(2) - 1e-6), why + " miss floor")
    if correct == n:
        require(total <= n * (math.log(VOCAB) + 1e-6), why + " hit ceiling")


def check_grid(grid, long):
    """Recover both sweeps and check convexity in each fixed cache's mixing weight."""
    sizes = ("0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1.0")
    edits = [f"{kind}_{s}" for kind in ("unit", "center", "raw") for s in sizes]
    masses = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35)
    cache = [
        (f"cache_{beta}_", "leave", masses) for beta in (0.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
    ]
    cache += [
        (f"mix_{e}_{beta}_", "local_" + e, (0.01, 0.05, 0.1))
        for e in edits
        for beta in (8.0, 16.0, 32.0)
    ]
    names = ["leave", "retain", "leave-hits", "retain-hits"]
    names += [side + "_" + e for side in ("local", "shared") for e in edits]
    names += [prefix + str(m) for prefix, _, weights in cache for m in weights]
    other = ["baseline"] + ["update_" + s for s in sizes[:4]]
    other += ["memory_" + str(m) for m in masses[:5]]
    fields(grid, names, "Development sweep")
    fields(long, other, "Retained-context sweep")
    for key, value in {**grid, **long}.items():
        real(value, key)
    for key in ("leave", "retain"):
        hits = real(grid[key + "-hits"], key, 0, 1) * DEV
        close(hits, round(hits), key + " development accuracy", 1e-8)
        check_loss(grid[key] * DEV, round(hits), DEV, key)
    close(long["baseline"], grid["retain"], "Retained-context baseline", 2e-6)
    for prefix, base, weights in cache + [("memory_", "baseline", masses[:5])]:
        scores = long if base == "baseline" else grid
        prev, loss, slope = 0.0, scores[base], -math.inf
        for w in weights:
            new = scores[prefix + str(w)]
            change = new - loss
            require(change <= math.log((1 - prev) / (1 - w)) + 1e-9, "Cache inflation bound")
            if prev:
                require(change >= math.log(prev / w) - 1e-9, "Cache improvement bound")
            secant = change / (w - prev)
            require(secant >= slope - 1e-8, "Nonconvex cache sweep")
            prev, loss, slope = w, new, secant
    for best in (
        *TAGS[1:],
        "cache_32.0_0.1",
        "mix_center_0.003_32.0_0.1",
        "update_0.003",
        "memory_0.01",
    ):
        series = other if best in other else names
        scores = long if best in other else grid
        family = best.split("_")[0] + "_"
        same(
            min((k for k in series if k.startswith(family)), key=scores.get),
            best,
            best + " optimum",
        )


def check_lock(plan):
    fields(
        plan,
        "inputs regression_input dev_rows eligible grid long_grid settings long_update "
        "long_cache policy_sha cv diagnostics penalties",
        "Lock",
    )
    same(plan["inputs"], stamp(), "Recipe or source fingerprints")
    same(
        [plan[k] for k in ("dev_rows", "eligible", "settings", "long_update", "long_cache")],
        [DEV, 602, TAGS, 0.003, 0.01],
        "Development settings",
    )
    hashes = [plan["regression_input"], plan["policy_sha"]]
    require(
        all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in hashes)
        and len(set(hashes)) == 2,
        "Private artifact fingerprints",
    )
    grid = plan["grid"]
    check_grid(grid, plan["long_grid"])
    cv = items(plan["cv"], len(PENALTIES), "Validation sweep")
    for entry, p in zip(cv, PENALTIES, strict=True):
        fields(entry, "penalty action_nll mixture_nll", "Validation")
        same(entry["penalty"], p, "Penalty order")
    expected = {
        key: min(cv, key=lambda e: e[metric])["penalty"]
        for key, metric in (("action", "action_nll"), ("gate", "mixture_nll"))
    }
    same(plan["penalties"], expected, "Separate validation choices")
    d = plan["diagnostics"]
    fields(
        d,
        "rows groups fold_rows gate_iterations gate_gradient_max action_counts mean_mass "
        "action_nll mixture_nll",
        "Fitted selector",
    )
    same([d["rows"], d["groups"], d["fold_rows"]], [DEV, 16, [DEV // 4] * 4], "Stream folds")
    count(d["gate_iterations"], 300, "Gate iterations")
    real(d["gate_gradient_max"], "Gate gradient")
    real(d["mean_mass"], "Average memory weight", MIN_MASS - 1e-12, 1 - MIN_MASS + 1e-12)
    decisions = items(d["action_counts"], 3, "Development actions")
    same(sum(count(n, DEV, "Development action") for n in decisions), DEV, "Development coverage")
    for entry in [*cv, d]:
        real(entry["action_nll"], "Selected-action loss", 0, sum(grid[k] for k in TAGS) + 6e-6)
        real(entry["mixture_nll"], "Mixture loss", 0, grid["leave"] - math.log(MIN_MASS) + 2e-6)
    if DEV in decisions:
        close(d["action_nll"], grid[TAGS[decisions.index(DEV)]], "Constant selector", 2e-6)


def check_signal(metrics, counts):
    # Every action contributes a subset of its repairs, breaks, unchanged hits and
    # unchanged misses. No collection of these categories can exceed its supply.
    initial = metrics["leave"][1]

    def categories(name):
        _, _, a, b = metrics[name]
        return a, b, initial - b, WIDTH - initial - a

    selected = categories("signal")
    supply = [categories(k) for k in ACTIONS]
    for mask in range(1, 15):

        def total(row):
            return sum(n for i, n in enumerate(row) if mask & (1 << i))

        maximum = sum(min(n, total(row)) for n, row in zip(counts, supply, strict=True))
        require(total(selected) <= maximum, "Infeasible token selection")
    if WIDTH in counts:
        same(metrics["signal"], metrics[ACTIONS[counts.index(WIDTH)]], "Constant token selection")
    upper = sum(metrics[k][0] for k, n in zip(ACTIONS, counts, strict=True) if n)
    require(metrics["signal"][0] <= upper + 1e-9, "Token selection loss")


def check_record(record):
    """Replay the block choices using only information available before each block."""
    fields(record, "history turns", "Group")
    past = [real(v, "Feedback") for v in items(record["history"], 3, "Feedback")]
    for turn in items(record["turns"], 2, "Scored blocks"):
        fields(turn, "methods counts", "Block")
        metrics, counts = turn["methods"], turn["counts"]
        fields(metrics, METHODS, "Block policies")
        fields(counts, "race signal mass", "Block choices")
        chosen = min(range(3), key=past.__getitem__)
        same(counts["race"], chosen, "Causal block choice")
        same(metrics["race"], metrics[ACTIONS[chosen]], "Block choice outcomes")
        signal = items(counts["signal"], 3, "Token choices")
        same(sum(count(n, WIDTH, "Token choice") for n in signal), WIDTH, "Token coverage")
        mass = real(
            counts["mass"], "Block mass", WIDTH * MIN_MASS - 1e-10, WIDTH * (1 - MIN_MASS) + 1e-10
        )
        baseline = count(items(metrics["leave"], 4, "Unedited")[1], WIDTH, "Base hits")
        same(metrics["leave"][2:], [0, 0], "Unedited changes")
        for k, entry in metrics.items():
            total, hits, fixed, broken = items(entry, 4, k)
            count(hits, WIDTH, k)
            count(fixed, WIDTH - baseline, k + " repairs")
            count(broken, baseline, k + " breaks")
            same(hits, baseline + fixed - broken, k + " paired hits")
            check_loss(total, hits, WIDTH, k)
        check_signal(metrics, signal)
        for method, original, w in (("memory", "leave", 0.1), ("retain_memory", "retain", 0.01)):
            require(
                metrics[method][0] <= metrics[original][0] - WIDTH * math.log1p(-w) + 1e-9,
                method + " loss bound",
            )
        # -log(1-w) lies below the chord connecting both clipped sigmoid endpoints.
        extra = -WIDTH * math.log1p(-MIN_MASS) + 15 * (mass - WIDTH * MIN_MASS) / (1 - 2 * MIN_MASS)
        require(
            metrics["tuned_memory"][0] <= metrics["leave"][0] + extra + 1e-9,
            "Learned memory loss bound",
        )
        # Against a 0.1 mixture the probability ratio lies between (1-m)/0.9
        # and m/0.1. Bound the log of its mean using the recorded total mass.
        mean = mass / WIDTH
        gain_limit = WIDTH * math.log((1 - mean) / 0.9 + mean / 0.1)
        for base in ("memory", "mixed"):
            gain = metrics[base][0] - metrics["tuned_" + base][0]
            require(
                WIDTH * math.log(MIN_MASS / 0.9) - 1e-8 <= gain <= gain_limit + 1e-8,
                "Fixed versus learned " + base,
            )
        past = [past[i] + metrics[k][0] / WIDTH for i, k in enumerate(ACTIONS)]


def interval(row, values, key):
    """Use the group differences to bound the paired bootstrap, without NumPy."""
    fields(row, "gain low high", key)
    mean = math.fsum(values) / GROUPS
    close(row["gain"], mean, key + " gain")
    lo = real(row["low"], key, min(values) - 2e-12, mean + 2e-12)
    hi = real(row["high"], key, mean - 2e-12, max(values) + 2e-12)
    # Conditional bootstrap variance of an equal-size group mean. Cantelli's
    # bound allows one percentage point of slack for finite Monte Carlo draws.
    variance = math.fsum((v - mean) ** 2 for v in values) / GROUPS**2
    radius = math.sqrt(variance * (1 / 0.015 - 1))
    require(
        lo <= hi and max(hi - mean, mean - lo) <= radius + 2e-12, "Implausible " + key + " interval"
    )
    if key == "accuracy":
        # 2.5th and 97.5th percentiles interpolate integer differences in 40ths.
        for endpoint in (lo, hi):
            scaled = endpoint * ROWS * 40
            close(scaled, round(scaled), "Accuracy quantile resolution", 1e-6)


def runtime(report, lock):
    same(report["lock"], lock, "Lock fingerprint")
    require(
        report["device"] in ("cpu", "cuda")
        and type(report["torch"]) is str
        and report["torch"].strip(),
        "Runtime",
    )


def check_summary(report, lock):
    fields(
        report,
        "groups targets methods choices comparisons draws seed lock device torch "
        "vocabulary records",
        "Evaluation",
    )
    runtime(report, lock)
    same(
        [report[k] for k in ("groups", "targets", "draws", "seed", "vocabulary")],
        [GROUPS, ROWS, 10000, 239107, VOCAB],
        "Evaluation specification",
    )
    records = items(report["records"], GROUPS, "Groups")
    for i, record in enumerate(records):
        try:
            check_record(record)
        except ValueError as exc:
            raise ValueError(f"Group {i + 1} — {exc}") from exc
    counts = [turn["counts"] for r in records for turn in r["turns"]]
    choices = report["choices"]
    fields(choices, "race_blocks signal_tokens mean_memory_mass", "Choices")
    same(
        choices["race_blocks"],
        [sum(c["race"] == i for c in counts) for i in range(3)],
        "Block totals",
    )
    same(
        choices["signal_tokens"],
        [sum(c["signal"][i] for c in counts) for i in range(3)],
        "Token totals",
    )
    close(choices["mean_memory_mass"], math.fsum(c["mass"] for c in counts) / ROWS, "Memory total")

    fields(report["methods"], METHODS, "Policy totals")
    metrics = {}
    for key, result in report["methods"].items():
        entries = [[t["methods"][key] for t in r["turns"]] for r in records]
        group = [[a + b for a, b in zip(*pair, strict=True)] for pair in entries]
        fields(result, "nats correct accuracy repaired broken", key)
        close(result["nats"], math.fsum(g[0] for g in group) / ROWS, key + " NLL")
        for i, label in enumerate(("correct", "repaired", "broken"), 1):
            same(result[label], sum(g[i] for g in group), key + " " + label)
        same(result["accuracy"], result["correct"] / ROWS, key + " accuracy")
        metrics[key] = [(g[0] / (2 * WIDTH), g[1] / (2 * WIDTH)) for g in group]

    fields(report["comparisons"], CONTRASTS, "Paired comparisons")
    for key, (a, b) in CONTRASTS.items():
        row = report["comparisons"][key]
        fields(row, "groups_lower groups_higher nats accuracy", key)
        pairs = list(zip(metrics[a], metrics[b], strict=True))
        gains = [y[0] - x[0] for x, y in pairs]
        same(row["groups_lower"], sum(g > 0 for g in gains), key + " wins")
        same(row["groups_higher"], sum(g < 0 for g in gains), key + " losses")
        interval(row["nats"], gains, "nats")
        interval(row["accuracy"], [x[1] - y[1] for x, y in pairs], "accuracy")


def verdict(report, key="local_over_shared"):
    a, b = CONTRASTS[key]
    pair = report["comparisons"][key]["nats"]
    return a if pair["low"] > 0 else b if pair["high"] < 0 else "inconclusive"


def exact_intervals(report):
    """Optional replay with the fingerprinted, NumPy-only reduction code."""
    replay = runpy.run_path(str(ROOT / "articles" / "outcome.py"))["report"]
    repeated = replay(report["records"])
    for key, pair in repeated["comparisons"].items():
        for metric in ("nats", "accuracy"):
            for field, x in pair[metric].items():
                close(report["comparisons"][key][metric][field], x, key + " bootstrap " + field)


def check_physical(report, lock):
    fields(report, "lock device torch block strengths groups", "Live replay")
    runtime(report, lock)
    same(report["block"], 2, "Replay block")
    same(report["strengths"], dict(shared=0.003, local=0.01), "Live write strengths")
    for group in items(report["groups"], 2, "Replay groups"):
        fields(group, "unchanged shared local", "Live policies")
        for key, row in group.items():
            fields(row, "targets winner_disagreements max_abs_loss changed_weights restored", key)
            same([row["targets"], row["restored"]], [WIDTH, True], "Replay size and restoration")
            count(row["winner_disagreements"], WIDTH, "Live disagreements")
            real(row["max_abs_loss"], "Live loss gap")
            changes = items(row["changed_weights"], 4 if key == "local" else 1, "Installed edits")
            if key == "unchanged":
                same(changes, [0], "Unedited model")
            else:
                for n in changes:
                    count(n, 896 * 4864, "Changed projection entries", 1)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def verify(folder=RESULTS, *, candidate=False, lock_only=False, exact=False):
    hashes = {}

    def read(name):
        raw = (folder / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        pin = ARCHIVE[name]
        require(hashes[name] == pin or (candidate and pin is None), name + " unpinned or changed")
        return json.loads(raw, object_pairs_hook=unique)

    plan = read("lock.json")
    check_lock(plan)
    summary = physical = None
    if not lock_only:
        for name in ("summary.json", "physical.json"):
            if candidate and ARCHIVE[name] is None and not (folder / name).exists():
                continue
            if name == "summary.json":
                summary = read(name)
                check_summary(summary, hashes["lock.json"])
                if exact:
                    exact_intervals(summary)
            else:
                physical = read(name)
                check_physical(physical, hashes["lock.json"])
    require(not exact or summary is not None, "Interval replay requires summary.json")
    return hashes, plan, summary, physical


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=RESULTS)
    cli.add_argument(
        "--candidate", action="store_true", help="Check available stages before pinning"
    )
    cli.add_argument("--lock-only", action="store_true", help="Only check development and source")
    cli.add_argument(
        "--exact", action="store_true", help="Replay bootstrap with NumPy and site packages"
    )
    args = cli.parse_args()
    try:
        hashes, plan, summary, physical = verify(
            args.results, candidate=args.candidate, lock_only=args.lock_only, exact=args.exact
        )
    except (
        OSError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        OverflowError,
        ImportError,
    ) as exc:
        cli.exit(1, f"Audit failed: {exc}\n")
    if args.candidate:
        print("Candidate check of available files.")
        for name, fingerprint in hashes.items():
            print(name, fingerprint)
    print(
        "Checked development sweeps, source files and both validation choices.",
        "Penalties",
        plan["penalties"],
    )
    if summary:
        print(f"Checked {GROUPS} groups and {ROWS:,} predictions per policy.")
        for key in (
            "local_over_shared",
            "local_over_leave",
            "race_over_local",
            "signal_over_local",
        ):
            pair = summary["comparisons"][key]["nats"]
            print(
                f"{key} {pair['gain']:+.6f} nats [{pair['low']:+.6f}, {pair['high']:+.6f}]",
                verdict(summary, key),
            )
        print(
            "Replayed 10,000 paired draws."
            if args.exact
            else "Checked interval bounds. Use --exact with NumPy to replay all draws."
        )
    if physical:
        for key in ("unchanged", "shared", "local"):
            entries = [group[key] for group in physical["groups"]]
            n = sum(r["winner_disagreements"] for r in entries)
            peak = max(r["max_abs_loss"] for r in entries)
            print(f"{key} live replay, {n}/768 top-token disagreements, peak loss gap {peak:.6g}.")
    print("The archive cannot reproduce private fits, token forecasts or physical edits.")
