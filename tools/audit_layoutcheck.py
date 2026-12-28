"""Reproduce layout comparisons from public aggregates using the Python standard library."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from layoutcheck import stats
from prospect import plan
from prospect.analysis import demand

PIN = "62c010fd99ce902055d85488d6e44c54a9936c23fb66243d6573a51492bde2ed"
VERSION = "WH-layoutcheck-1"


def read(path):
    return json.loads(path.read_bytes())


def verify(root=ROOT, pin=PIN):
    folder = root / "results/layoutcheck"
    release = folder / "release.json"
    demand(stats.sha(release) == pin, "Untrusted layout release")
    code = root / "layoutcheck"
    files = {
        p.relative_to(root).as_posix(): stats.sha(p) for p in [*code.glob("*.py"), code / "plan.md"]
    }
    reports = {
        p.relative_to(root).as_posix(): stats.sha(p) for p in folder.glob("*.json") if p != release
    }
    demand(
        read(release) == {"version": VERSION, "files": files | reports},
        "Changed code or public report",
    )
    protocol = folder / "protocol.json"
    commitment = folder / "commitment.json"
    earlier = root / plan.PUBLIC
    original = stats.sha(earlier / "large-commitment.json")
    demand(
        read(protocol)
        == {
            "version": VERSION,
            "upstream": stats.sha(earlier / "scale.json"),
            "original": original,
            "blocks": [16, 16, 16, 48],
            "batch": 8,
            "files": files,
        },
        "Different feature protocol or reference",
    )
    seal = read(commitment)
    demand(
        seal["version"] == VERSION
        and seal["protocol"] == stats.sha(protocol)
        and seal["original"] == original
        and set(seal["modes"]) == set(stats.MODES[1:]),
        "Different prediction commitment",
    )
    for mode in seal["modes"].values():
        digests = mode["predictions"]
        demand(
            len(digests) == len(set(digests)) == len(stats.RUNS) == 80
            and all(re.fullmatch("[0-9a-f]{64}", s) for s in [mode["features"], *digests]),
            "Expected a feature digest and 80 distinct trajectory digests",
        )
    data = read(folder / "counts.json")
    demand(
        data["commitment"] == stats.sha(commitment) and data["protocol"] == stats.sha(protocol),
        "Different forecast provenance",
    )
    summary = stats.scores(data, stats.original(root))
    demand(summary == read(folder / "summary.json"), "Changed aggregate or bootstrap interval")
    prior = read(earlier / "large-stats.json")
    reference = summary["modes"]["original"]
    demand(
        reference["panel"] == prior["new"]["checked"]
        and reference["return"] == prior["final"]["checked"]
        and reference["fold_gain"] == prior["fold_deltas"],
        "Original aggregation differs from the published study",
    )
    for name, pair in summary["pairs"].items():
        print(name, "difference in panel gains", pair["gain"], "return difference", pair["return"])
    print("Verified all 80 matched schedules from counts. Private forward passes were not rerun.")


if __name__ == "__main__":
    verify()
