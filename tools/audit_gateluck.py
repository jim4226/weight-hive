"""Check the public random-admission trajectories and statistics using only Python 3.11."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from gateluck import summary as s
from prospect import plan, tasks

PIN = "c90859f31a127f60fc8c2ac7e670dd4fb63fb3973653e5d8bb275d410a15ef3a"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    check(tasks.serialize(value) == raw, "Noncanonical JSON in " + str(path))
    return value


def forecasts(record):
    hashes = record["hashes"]
    check(
        len(hashes) == len(set(hashes)) == 80
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in [record["stamp"], *hashes]),
        "Expected 80 distinct prediction digests",
    )


def audit_model(model, raw, original, widths, current, prior):
    forecasts(current)
    forecasts(prior)
    check(
        current["stamp"] == s.stamp(s.sha(s.SPEC), model, prior["stamp"])
        and raw["model"] == original["model"] == model
        and raw["commitment"] == s.sha(s.LOCK)
        and original["commitment"] == s.sha(s.BASE / "commitment.json")
        and raw["forecasts"] == tasks.hashed(current)
        and raw["reference"] == original["forecasts"] == tasks.hashed(prior),
        "Different forecasts or feature source",
    )
    check(
        raw["sizes"] == original["sizes"] == widths
        and raw["counts"]["probation"] == original["counts"]["probation"],
        "Different probation scores",
    )
    summary = s.scores(raw)
    reference = summary["results"]["probation"]
    moves = original["movements"]["probation"]
    for key in ("kept", "shared", "saved", "pending", "eligible"):
        check(reference[key] == moves[key], "Different probation action total")
    for record, shadow in zip(
        raw["records"]["probation"], original["probation_shadow"], strict=True
    ):
        check(
            [int(c == "A") for c in record if c in "Ar"] == [r[0] for r in shadow],
            "Different probation admission sequence",
        )
    return summary


def verify(pin, folder=s.PUBLIC, probation=s.BASE):
    check(s.sha(s.RELEASE) == pin, "Untrusted release")
    check(s.RELEASE.read_bytes() == s.release(folder), "Changed commitment or aggregates")
    check(s.SPEC.read_bytes() == s.protocol(), "Changed random admission protocol")
    protocol = load(s.BASE / "protocol.json")
    questions = load(s.BASE / "questions.json")
    for files in (protocol["files"], questions["source"]["files"]):
        for name, digest in files.items():
            path = Path(name).resolve()
            check(path.is_relative_to(Path.cwd()) and s.sha(path) == digest, "Changed " + name)
    widths = [questions["counts"].get(str(i), 0) for i in plan.STUDY]
    check(
        protocol["questions"] == tasks.hashed(questions)
        and protocol["schedule"] == tasks.hashed(s.RUNS)
        and tuple(protocol["models"]) == s.MODELS
        and sum(widths) == questions["questions"] == 1746
        and sum(w > 0 for w in widths) == questions["retained"] == 55,
        "Changed task set, question counts or schedule",
    )
    current = load(s.LOCK)
    prior = load(s.BASE / "commitment.json")
    check(
        current["protocol"] == s.sha(s.SPEC)
        and current["probation"] == tasks.hashed(prior)
        and prior["protocol"] == tasks.hashed(protocol)
        and set(current["experiments"]) == set(prior["experiments"]) == set(s.MODELS),
        "Different commitment chain",
    )
    for model in s.MODELS:
        raw = load(folder / f"{model}-counts.json")
        original = load(probation / f"{model}-counts.json")
        summary = audit_model(
            model, raw, original, widths, current["experiments"][model], prior["experiments"][model]
        )
        check(summary == load(folder / f"{model}-summary.json"), "Changed statistics")
        print(model, "probation minus adaptive", summary["contrasts"]["probation-adaptive"]["new"])
    print("Verified 960 random histories against 240 paired references from aggregate records.")


if __name__ == "__main__":
    os.chdir(ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=s.PUBLIC, help="Control aggregates")
    cli.add_argument("--probation", type=Path, default=s.BASE, help="Reference aggregates")
    cli.add_argument("--sha256", default=PIN, help="Override the release pin for staging")
    args = cli.parse_args()
    verify(args.sha256, args.folder, args.probation)
