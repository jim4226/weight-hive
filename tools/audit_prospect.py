"""Offline audit of the preprint experiments. No network, NumPy or model files."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from prospect import (  # noqa: E402
    analysis,
    arrival,
    matched,
    paired_plan,
    paired_summary,
    plain_summary,
    plan,
)

FOLDER = ROOT / plan.PUBLIC
PIN = "ef1ecca2b48cc02ba63e886a0b5eb9b0d47ce3fb526cb79111bf30240bc4d977"
MODELS = (*plan.MODELS, "large")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name):
    return json.loads((FOLDER / (name + ".json")).read_bytes())


def verify_sources(name):
    data = read(name)
    for key, digest in data["files"].items():
        path = ROOT / key
        check(
            path.resolve().is_relative_to(ROOT) and sha(path) == digest,
            "Changed source " + key,
        )
    return data


def check_physical(model, spec, record):
    report = read(model + "-physical")
    check(report["protocol"] == spec and report["model"] == model, "Physical run")
    check(report["source"] == record["source"], "Different input cache")
    check(
        [report["baseline"], report["prediction"]] == record["hashes"][:2],
        "Wrong trace",
    )
    check(
        report["trajectory"] == 1
        and (report["fold"], report["seed"], report["flip"]) == (0, 0, 0),
        "Replay index",
    )
    check(report["restored"] is True, "Last layer was not restored")
    check(set(report["policies"]) == {"checked", "student"}, "Missing path")
    src = sha(ROOT / "prospect/physical.py")
    if model == "large":
        check(
            report["supplement"] == sha(FOLDER / "scale.json")
            and report["replay_source"] == src,
            "Wrong scale run",
        )
        src = sha(ROOT / "prospect/scale_check.py")
    check(report["verifier"] == src, "Changed verifier")
    for name, trace in report["policies"].items():
        v = trace["votes"]
        check(
            (v["decisions"], v["prompt_rows"], v["digit_logits"]) == (44, 528, 1584),
            "Vote counts",
        )
        check(
            trace["installs"] == trace["restores"] and trace["changed_installs"] > 0,
            "Physical patch",
        )
        cases = trace["answers"]
        check(
            {k: d["rows"] for k, d in cases.items()}
            == dict(parent=176, candidate=176, panel=55, **{"return": 176}),
            "Answer counts",
        )
        diff = sum(rec["disagreements"] for rec in cases.values())
        archived = sum(rec["archived_disagreements"] for rec in cases.values())
        print(
            f"  {name}: {v['suggestion_disagreements']} vote, {diff} replay and {archived} archive differences"
        )


def check_model(model, spec):
    filename = "large-commitment" if model == "large" else "commitment"
    seal = read(filename)
    check(seal["protocol"] == spec, "Wrong protocol")
    if model == "large":
        check(seal["supplement"] == sha(FOLDER / "scale.json"), "Scale commitment")
    record = seal["experiments"][model]
    check(
        len(record["hashes"]) == 81 and all(len(h) == 64 for h in record["hashes"]),
        "Missing run",
    )
    counts, probes = analysis.read(FOLDER, model)
    if model == "qwen":
        rows = probes["runs"][0]["decisions"][plan.TRAJECTORIES.index("checked")]
        check(
            [rows[i - 1] for i in (3, 12, 20)]
            == [
                [2, 2, 8, 12, 9, 8, 9, 13, 10, 7],
                [2, 0, 10, 15, 8, 7, 9, 6, 11, 6],
                [1, 1, 13, 16, 8, 9, 13, 15, 7, 7],
            ],
            "Examples in Table 1b",
        )
    check(
        counts["commitment"] == sha(FOLDER / (filename + ".json")),
        "Mismatched score input",
    )
    check(counts["model"] == model and counts["protocol"] == spec, "Mismatched model")
    derived = analysis.aggregate(counts, probes)
    check(derived == read(model + "-stats"), "Summary mismatch for " + model)
    for name, decisions in derived["decisions"].items():
        check(
            sum(decisions["offered"]) == sum(decisions["kept"]) == 3520,
            "Missing interventions",
        )
        check(
            decisions["kept"][0] - decisions["offered"][0] == decisions["vetoed"],
            "Missing vetoes",
        )
        a = derived["decomposition"][name]
        check(
            abs(a["local"] + a["later"] + a["inherited"] - a["total"]) < 3e-6,
            "Inconsistent components",
        )
    measured = derived["contrasts"]["new checked - base"]
    print(
        model,
        "new task gain (pp)",
        measured["delta"],
        "paired range",
        measured["interval"],
    )
    check_physical(model, spec, record)
    more = read(model + "-paired-counts")
    check(more["source"] == sha(FOLDER / (model + "-counts.json")), "Wrong initial run")
    check(more["commitment"] == sha(paired_plan.SEAL), "Wrong secondary run")
    paired = paired_summary.aggregate(more, counts)
    check(paired == read(model + "-paired-stats"), "Wrong same-state statistics")
    print("  fixed teacher run (pp)", paired["delta"]["distill"]["delta"])


def verify_plain():
    src = verify_sources("plain-sources")
    docs = src["passagedigests"]
    check(len(docs) == len(set(docs)) == 64 and len(src["targets"]) == 16, "Text split")
    spec = verify_sources("plain-protocol")
    check(
        spec["pairs"] == sha(paired_plan.SPEC)
        and spec["documents"] == sha(FOLDER / "plain-sources.json"),
        "Text source",
    )
    x = read("plain")
    check(
        x["source"] == sha(FOLDER / "plain-protocol.json") and x["model"] == "qwen",
        "Text analysis",
    )
    check(
        x["primary"] == sha(FOLDER / "commitment.json")
        and x["paired"] == sha(paired_plan.SEAL),
        "Mixed endpoints",
    )
    check(
        x["summary"] == plain_summary.aggregate(x["rows"]),
        "Inconsistent full-vocabulary losses",
    )
    log = x["live"]
    check(
        log["restored"] is True
        and log["patches"]["restores"] == log["patches"]["installs"] == 5,
        "Text restoration",
    )
    check(
        set(log["scores"]) == set(("start", *plain_summary.TAGS))
        and all(v["rows"] == 32 for v in log["scores"].values()),
        "Text score validation",
    )
    print("Checked 64 passages and 320 shared endpoints across 4 policies.")


def verify_layout():
    report = read("layout")
    first = read("large-physical")
    check(
        report["post_hoc"] is True and report["mode"] == "all",
        "Missing complete layout replay",
    )
    for field, path in (
        ("prior", FOLDER / "large-physical.json"),
        ("verifier", ROOT / "prospect/layout.py"),
        ("commitment", FOLDER / "large-commitment.json"),
    ):
        check(report[field] == sha(path), "New layout source " + field)
    for field in ("baseline", "prediction", "source", "protocol", "supplement"):
        check(first[field] == report[field], "Layout fingerprint " + field)
    check(
        report["restored"]
        and report["physical"]["installs"] == report["physical"]["restores"],
        "Projection restore failed",
    )
    size = report["population"]
    check(all(report["total"][k] == v for k, v in size.items()), "Sampled layout")
    for tag, records in report["population_by_role"].items():
        for role, rec in records.items():
            earlier = first["policies"][tag]["answers"][role]
            diff = first["batch_effects"][tag][role]
            check(
                rec["rows"] == earlier["rows"]
                and rec["saved_rows"] == earlier["archived_rows"]
                and rec["changes"] == diff["disagreements"]
                and rec["saved_changes"] == earlier["archived_disagreements"],
                "Changed layout observations",
            )
    for key, value in size.items():
        check(
            value
            == sum(
                d[key]
                for rec in report["population_by_role"].values()
                for d in rec.values()
            ),
            "Layout total " + key,
        )
    total = report["total"]
    check(
        size["rows"] == 2 * 583 and size["saved_rows"] == 1090,
        "Unexpected replay sample size",
    )
    print(
        f"Layout replay: {total['live_changes']} / {size['rows']} switched with different batches, "
        f"{total['original']['saved_disagreements']} archived mismatches with original layout."
    )


def main():
    check(sha(FOLDER / "release.json") == PIN, "Unexpected study release")
    verify_sources("release")
    verify_sources("cohort")
    lock = verify_sources("protocol")
    spec = sha(FOLDER / "protocol.json")
    check(verify_sources("scale")["protocol"] == spec, "Scale protocol drift")
    schedule = (json.dumps(list(plan.runs()), separators=(",", ":")) + "\n").encode()
    check(
        hashlib.sha256(schedule).hexdigest() == lock["schedules"],
        "Unexpected test order",
    )
    check(list(plan.POLICIES) == lock["policies"], "Unmatched controls")
    cohort = read("tasks")
    ids = cohort["tasks"]
    check(len(set(t["group"] for t in ids)) == len(ids) == 60, "Task groups")
    check(
        len(set(t["category"] for t in ids[5:])) == 26
        and cohort["sizes"] == [16, 16, 16, 48],
        "Cohort",
    )
    pair = verify_sources("pairs")
    check(
        pair["protocol"] == spec and pair["supplement"] == sha(FOLDER / "scale.json"),
        "Changed supplement",
    )
    check(pair["policies"] == list(paired_plan.POLICIES), "Missing supplemental arm")
    evidence = read("pairs-commitment")
    check(evidence["source"] == sha(paired_plan.SPEC), "Wrong paired schedule")
    for m in MODELS:
        entries = evidence["experiments"][m]
        check(
            len(entries) == 80 and all(len(e) == 64 for e in entries),
            "Incomplete extension",
        )
        check_model(m, spec)
    verify_plain()
    verify_layout()
    check(read("arrival") == arrival.report(FOLDER), "New arrival scores changed")
    check(read("matched") == matched.study(FOLDER), "One-step effects changed")
    print(
        "Verified the frozen methods, task counts, placement rules, aggregate contrasts and physical replay records."
    )
    print(
        "An offline check cannot independently certify the private forward passes or the order in which they were run."
    )


if __name__ == "__main__":
    main()
