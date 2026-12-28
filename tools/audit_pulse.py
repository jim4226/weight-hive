"""Recompute paired comparisons from the rolling study with the standard library."""

from __future__ import annotations

from hashlib import sha256
import math
import runpy
import sys

if __package__:
    from . import audit_veto as prior
else:
    from pathlib import Path

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_veto as prior

ROOT = prior.ROOT
PATH = ROOT / "results/pulse"
LOCK = "60d50c313e04e016bba651549f4e407ee7e30a7eeea6f463e6f52743b6391a89"
PIN = "6212d0196a84198329569e3ddb4ecd8b178f8fa8cfd2c7a50d93595eade8e4bf"
METHODS = "base write call stale initial next across prev cache call_cache uniform mix select retrieve".split()
DOMAINS = prior.DOMAINS
CONTEXTS = ("full", "reset")
WIDTH = 4 * 288
require, same, items = prior.require, prior.same, prior.items
fields, integer, real, load = prior.fields, prior.integer, prior.real, prior.load


def protocol():
    prior.protocol()
    plan = load(PATH / "lock.json", LOCK)
    same([plan["veto"], plan["earlier_result"]], [prior.LOCK, prior.PIN], "Prior evidence")
    expected = {
        k: sha256((ROOT / "pulse" / k).read_bytes()).hexdigest()
        for k in ("source.py", "engine.py", "study.py", "memory.py", "outcome.py", "design.md")
    }
    same(plan["files"], expected, "Code or design")
    same(plan["methods"], METHODS, "Methods")
    return plan


def check(row):
    fields(row, "metrics route posterior actions losses", "Row")
    metrics = row["metrics"]
    fields(metrics, METHODS, "Methods")
    baseline = integer(items(metrics["base"], 4, "Base")[1], range(WIDTH + 1), "Hits")
    for name in METHODS:
        loss, count, better, worse = items(metrics[name], 4, name)
        real(loss, "Loss")
        integer(count, range(WIDTH + 1), "Count")
        integer(better, range(WIDTH - baseline + 1), "Gains")
        integer(worse, range(baseline + 1), "Lost")
        require(count == baseline + better - worse, "Hit identity")
        if name == "base":
            require(better == worse == 0, "Self comparison")
    for lane in items(row["route"], 4, "Routes"):
        for key in items(lane, 3, "Blocks"):
            integer(key, range(4), "Selected owner")
    error = 0
    evidence = []
    for j in range(4):
        decisions = items(items(row["actions"], 4, "Choices")[j], 3, "Options")
        for v in decisions:
            integer(v, range(289), "Choice count")
        require(sum(decisions) == 288 and decisions[0] >= 1, "No initial baseline")
        probs = items(items(row["posterior"], 4, "Masses")[j], 3, "Posterior")
        for p in probs:
            real(p, "Initial share", 1 / 3 - 1e-9, 288 - 2 / 3 + 1e-9)
        require(abs(math.fsum(probs) - 288) < 1e-7, "Posterior failed to normalize")
        losses = items(items(row["losses"], 4, "Lane scores")[j], 3, "Competing losses")
        for value in losses:
            real(value, "Loss")
        start = min(losses)
        evidence.append(
            start + math.log(3) - math.log(math.fsum(math.exp(start - x) for x in losses))
        )
    for i, m in enumerate(METHODS[:3]):
        total = math.fsum(r[i] for r in row["losses"])
        require(abs(total - metrics[m][0]) < 1e-7, "Group loss vs four lanes")
    error = abs(math.fsum(evidence) - metrics["mix"][0])
    require(error < 0.001, "Cumulative probability mismatch")
    return error


def physical(batch):
    keys = [(t, b, m) for t in (0, 143, 287) for b in (False, True) for m in (1, 2)]
    pairs = []
    for obs, (t, b, m) in zip(items(batch, 12, "Fresh forwards"), keys, strict=True):
        i, c, k, hidden, distribution, agrees = items(obs, 6, "Probe")
        integer(i, (t,), "Step")
        integer(k, (m,), "Branch")
        require(c is b and type(agrees) is bool, "Context or winner flag")
        real(hidden, "Residual max error")
        real(distribution, "Log probability max error")
        pairs.append((hidden, distribution, agrees))
    return pairs


def verify():
    plan = protocol()
    data = load(PATH / "summary.json", PIN)
    fields(data, "lock torch device restored summary groups checks", "Study")
    same(
        [data["lock"], data["torch"], data["device"], data["restored"]],
        [LOCK, "2.5.1+cu121", "cuda", True],
        "Run",
    )
    groups = data["groups"]
    fields(groups, DOMAINS, "Sources")
    fields(data["checks"], DOMAINS, "Probe domains")
    errors = []
    probes = []
    for d in DOMAINS:
        for record in items(groups[d], plan["per_domain"], "Study groups"):
            fields(record, CONTEXTS, "Shared targets")
            for regime in CONTEXTS:
                errors.append(check(record[regime]))
            same(record["full"]["route"], record["reset"]["route"], "Different prefix selection")
        for batch in items(data["checks"][d], plan["per_domain"] // plan["batch"], "Batches"):
            probes.extend(physical(batch))
    reducer = runpy.run_path(str(ROOT / "pulse/outcome.py"))
    same(
        [
            reducer["SEED"],
            reducer["DRAWS"],
            reducer["METHODS"],
            [list(x) for x in reducer["PAIRS"]],
        ],
        [plan["bootstrap"], plan["draws"], plan["methods"], plan["paired"]],
        "Reduction inputs",
    )
    report = reducer["report"](groups)
    same(report, data["summary"], "Recomputed totals or intervals")
    for ctx in CONTEXTS:
        combined = report[ctx]["all"]
        same(combined["targets"], 48384, "Denominator")
        contrast = combined["contrasts"]["call_over_write"]
        tables = [q[ctx]["metrics"] for d in DOMAINS for q in groups[d]]
        saved = math.fsum(r["write"][0] - r["call"][0] for r in tables) / 48384
        require(abs(contrast["nats"] - saved) < 1e-10, "Primary difference")
        same(contrast["net"], sum(r["call"][1] - r["write"][1] for r in tables), "Additional hits")
    return report, probes, max(errors)


if __name__ == "__main__":
    try:
        summary, probes, error = verify()
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, OSError) as exc:
        sys.exit(f"Rolling study audit failed. {exc}")
    print(
        f"Verified 42 groups twice, including the mixture likelihood identity (max error {error:.3g})."
    )
    print(
        f"{len(probes)} direct weight installs, {sum(not p[2] for p in probes)} top changes, "
        f"maximum log probability gap {max(x[1] for x in probes):.6g}."
    )
    for key in CONTEXTS:
        diff = summary[key]["all"]["contrasts"]["call_over_write"]
        print(
            f"{key}   call vs write   {diff['nats']:+.6f} nats saved   {diff['net']:+} net correct"
        )
