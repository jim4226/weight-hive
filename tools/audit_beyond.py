"""Independently check the exam identities and count accounting, using the stdlib."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from beyond import analysis  # noqa: E402

HERE = ROOT / "results/beyond"
ORIGINAL = ROOT / "results/prospect"
PIN = "d9022aa4d64c0c9bf7778f74f8780160ff5310719c083e29f812d3ac01274f49"


def check(flag, message):
    if not flag:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify():
    release = HERE / "release.json"
    check(sha(release) == PIN, "Missing or changed exam release")
    for name, expected in read(release)["files"].items():
        p = ROOT / name
        check(
            p.resolve().is_relative_to(ROOT) and sha(p) == expected,
            "Changed file " + name,
        )
    analysis_plan = read(HERE / "plan.json")
    for name, expected in analysis_plan["files"].items():
        p = ROOT / name
        check(
            p.resolve().is_relative_to(ROOT) and sha(p) == expected,
            "Changed plan input " + name,
        )
    check(
        analysis_plan["inputs"] == sha(HERE / "sample.json"), "Study sample was changed"
    )
    check(
        analysis_plan["original"] == sha(ORIGINAL / "protocol.json"),
        "Protocol mismatch",
    )
    check(
        analysis_plan["secondary"] == sha(ORIGINAL / "pairs.json"),
        "Second plan mismatch",
    )
    record = read(HERE / "commitment.json")
    check(
        record["source"]
        == dict(
            plan=sha(HERE / "plan.json"),
            main=sha(ORIGINAL / "commitment.json"),
            paired=sha(ORIGINAL / "pairs-commitment.json"),
        ),
        "Incorrect history hashes",
    )
    selection = read(HERE / "sample.json")
    check(selection["original"] == sha(ORIGINAL / "tasks.json"), "Source task manifest")
    check(
        selection["source"] == sha(ROOT / "beyond/inputs.json"), "Source exam manifest"
    )
    names = list(selection["subjects"])
    check(len(names) == 21 and analysis_plan["size"] == [21, 40], "Expected 840 stems")
    for s in selection["subjects"].values():
        check(
            len(set(s["rows"])) == len(s["rows"]) == 40
            and min(s["rows"]) >= 0
            and max(s["rows"]) < s["n"],
            "Incorrect indices",
        )
    for model in ("qwen", "smol"):
        sample = read(HERE / (model + ".json"))
        check(
            sample["model"] == model
            and sample["commitment"] == sha(HERE / "commitment.json"),
            "Exam results were not bound to the predictions",
        )
        stats = record["models"][model]
        check(
            len(stats["hashes"]) == len(names)
            and all(len(h) == 64 for h in stats["hashes"]),
            "Missing prediction hashes",
        )
        check(abs(stats["info"]["ba"] - 1) < 1e-10, "Incorrect direction")
        replay = stats["replay"]
        check(
            replay["restores"] == replay["installs"] == 105
            and replay["questions"] == 1050,
            "Unknown physical sample",
        )
        diagnostic = dict(
            restored=replay["restores"] == replay["installs"],
            all_changed=replay["installs"] == replay["changed_installs"],
            predictions_match=replay["disagreements"] == 0,
            within_001=replay["max_error"] <= 0.001,
        )
        check(diagnostic == stats["checks"], "Live check status mismatch")
        check(
            names == sample["subjects"]
            and set(sample["counts"]) == set(analysis_plan["arms"]),
            "Incomplete experiment",
        )
        summary = analysis.aggregate(sample["counts"])
        check(summary == sample["summary"], "Drift in effect, changes or intervals")
        rechecked = analysis.behavior(sample["patterns"], sample["counts"])
        check(rechecked == sample["responses"], "Response pattern drift")
        for tag in ("checked", "distill"):
            s = summary[tag]
            changes = ", ".join(
                code + " " + str(round(s[code]["single"]["end"]["delta"], 3))
                for code in analysis_plan["rotations"]
            )
            print(model, tag, "percentage point changes", changes)
        print(
            "Physical comparisons",
            replay["questions"],
            "differing choices",
            replay["disagreements"],
        )
    print(
        "Verified both external exams from released counts. No texts, keys or predictions read."
    )


if __name__ == "__main__":
    verify()
