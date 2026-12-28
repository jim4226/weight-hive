"""Audit the third-window replay, including a telescoping likelihood identity."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
import runpy
import sys

if __package__:
    from . import audit_dose as prior
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_dose as prior

ROOT = prior.ROOT
PATH = ROOT / "results/veto"
LOCK = "6cd3b5f866f04414e638fe81ca0027d22d2499fbcb06efce7db50f0eaabceaee"
ORDER = "8825fb58b2cea94d26e270c96a07dc07713f66ee4530d8202aaf1e98dfee23ba"
PIN = "ac4db53239fb8a006ea62f51f41066a10c84c92cc12282bcf75946a02b042247"
require, same, fields, items = prior.require, prior.same, prior.fields, prior.items
integer, real = prior.integer, prior.real
DOMAINS = prior.TYPES
cell = prior.base.rows.cell
load = prior.base.load


def protocol():
    prior.protocol()
    p = load(PATH / "lock.json", LOCK)
    same([p["dose"], p["earlier_result"]], [prior.LOCK, prior.PIN], "Earlier study changed")
    names = ("design.md", "study.py", "outcome.py", "rules.py", "source.py", "engine.py")
    same(
        p["files"],
        {n: sha256((ROOT / "veto" / n).read_bytes()).hexdigest() for n in names},
        "Inputs",
    )
    return p


def _lse(values):
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(z - peak) for z in values))


def _check_marginal(total, prior_scores, options):
    """Mixture loss = initial log evidence less final log evidence."""
    expected = _lse(prior_scores) - _lse(
        [v - r[0] for v, r in zip(prior_scores, options, strict=True)]
    )
    delta = abs(expected - total[0])
    require(delta < 1e-5, "Inconsistent sequence probability")
    return delta


def _identical(total, reference):
    same(total[1:], reference[1:], "Expected same winning predictions")
    require(abs(total[0] - reference[0]) < 1e-8, "Expected same losses")


def validate(row, plan):
    fields(
        row,
        "nearest best gains start mass picked switches extra final metrics options owner",
        "Request",
    )
    owner = integer(row["owner"], range(5), "Owner")
    closest = integer(row["nearest"], range(1, 5), "Activation choice")
    best = integer(row["best"], range(1, 5), "Best preview")
    gain = [real(x, "Gain", -math.inf) for x in items(row["gains"], 4, "Visible gains")]
    same(best, gain.index(max(gain)) + 1, "Best source")
    options = items(row["options"], 7, "Endpoints")
    cell(options[0], unchanged=True)
    for x in options:
        cell(x, options[0])
    table = row["metrics"]
    fields(table, plan["methods"], "Methods")
    for x in table.values():
        cell(x, options[0])
    fixed = dict(
        leave=0,
        write=1,
        call=2,
        forced=closest + 2,
        accept=best + 2,
        identity=owner + 2 if owner else 0,
    )
    for tag, i in (("check", closest), ("preview", best)):
        for alt, suffix in enumerate(("", "_write", "_call")):
            fixed[tag + suffix] = i + 2 if gain[i - 1] >= plan["cutoff"] else alt
    for k, i in fixed.items():
        same(table[k], options[i], "Wrong counterfactual " + k)

    logratio = 31 * max(gain) - math.log(2)
    expected = math.exp(logratio - _lse([0, logratio]))
    start = real(row["start"], "Start", 0, 1)
    require(abs(start - expected) < 1e-10, "Wrong starting probability")
    for x in items(row["mass"], 4, "Mean weights"):
        real(x, "Text mass", 0, 1 + 1e-12)
    hits = integer(row["picked"], range(97), "Preferred source count")
    switches = integer(row["switches"], range(96), "Route change count")
    require(
        int(0 < hits < 96) <= switches <= min(95, 2 * min(hits, 96 - hits)), "Impossible changes"
    )
    first_text = start > 0.5
    if abs(start - 0.5) > 1e-10:
        nonempty = hits if first_text else 96 - hits
        require(
            1 + switches // 2 <= nonempty and (switches + 1) // 2 <= 96 - nonempty,
            "Impossible first route",
        )
    if hits in (0, 96):
        _identical(table["pick"], options[best + 2 if hits else 0])

    step = integer(row["extra"], range(97), "Stop")
    winner = integer(row["final"], (-1, 0, best), "Final choice")
    same(step == 96, winner == -1, "Unresolved request")
    certain = max(start, 1 - start)
    if abs(certain - plan["confidence"]) > 1e-10:
        same(step == 0, certain >= plan["confidence"], "Wrong immediate decision")
    if step == 0:
        same(winner, best if first_text else 0, "Wrong stopping choice")
        _identical(table["commit"], options[best + 2 if winner else 0])
    if step == 96:
        _identical(table["commit"], table["revisit"])
    # Four independently recoverable soft policies. No neural network is required.
    logprior = [math.log(2)] + [31 * g for g in gain]
    err = [_check_marginal(table["all"], logprior, [options[0], *options[3:]])]
    for tag, i in (("revisit", best), ("restart", best), ("nearby", closest)):
        first = 0.0 if tag == "restart" else logprior[i]
        err.append(_check_marginal(table[tag], [logprior[0], first], [options[0], options[i + 2]]))
    return max(err)


def verify():
    plan = protocol()
    d = load(PATH / "summary.json", PIN)
    fields(d, "groups summary lock torch device restored", "Experiment")
    same(
        [d["lock"], d["torch"], d["device"], d["restored"]],
        [LOCK, "2.5.1+cu121", "cuda", True],
        "Run",
    )
    fields(d["groups"], DOMAINS, "Corpora")
    errors = []
    owners = []
    for domain in DOMAINS:
        for g in items(d["groups"][domain], plan["per_domain"], domain):
            for r in items(g, 12, "Requests"):
                errors.append(validate(r, plan))
                owners.append(r["owner"])
            same(sorted(x["owner"] for x in g), [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], "Sources")
    require(sha256(bytes(owners)).hexdigest() == ORDER, "Request order")
    reducer = runpy.run_path(str(ROOT / "veto/outcome.py"))
    same(
        [
            reducer["SEED"],
            reducer["DRAWS"],
            reducer["METHODS"],
            [list(x) for x in reducer["PAIRS"]],
        ],
        [plan["bootstrap"], plan["draws"], plan["methods"], plan["paired"]],
        "Intervals",
    )
    recomputed = reducer["report"](d["groups"], plan["cutoff"])
    same(recomputed, d["summary"], "Summary changed")
    rows = [r for domain in DOMAINS for g in d["groups"][domain] for r in g]
    total = recomputed["all"]
    same(total["targets"], 41472, "Target count")
    delta = [r["metrics"]["preview"][0] - r["metrics"]["revisit"][0] for r in rows]
    require(
        abs(math.fsum(delta) / 41472 - total["contrasts"]["revisit_over_preview"]["nats"]) < 1e-11,
        "Primary gain",
    )
    return recomputed, max(errors)


if __name__ == "__main__":
    try:
        report, error = verify()
    except (ValueError, OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        sys.exit(f"History check failed. {exc}")
    print(
        f"Verified 432 decisions, methods, group intervals and 1,728 mixture identities (max error {error:.3g})."
    )
    for name in ("all", "returning", "new"):
        s = report[name]
        v = s["contrasts"]["revisit_over_preview"]
        print(
            f"{name} {s['targets']:,} predictions. Revisiting saved {v['nats']:+.6f} nats/token ({v['net']:+} answers)."
        )
