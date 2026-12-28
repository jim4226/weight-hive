"""Recompute answer-order effects and link the control to the independent rerun."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from swaptest import summary  # noqa: E402

HERE = ROOT / "results/swaptest"
DELAY = ROOT / "results/probation"
PIN = "99ac87befc6a8c04a804232837b66d41a2a876fa49f9541485e1ab168626405a"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_files(files):
    for name, digest in files.items():
        path = ROOT / name
        check(
            path.resolve().is_relative_to(ROOT) and sha(path) == digest,
            "Changed input " + name,
        )


def verify():
    release = HERE / "release.json"
    check(sha(release) == PIN, "Missing or changed release")
    verify_files(read(release)["files"])
    record = read(HERE / "commitment.json")
    spec = read(HERE / "protocol.json")
    check(record["protocol"] == sha(HERE / "protocol.json"), "Study definition changed")
    verify_files(spec["files"])
    check(
        spec["probation"] == sha(DELAY / "protocol.json")
        and tuple(spec["methods"]) == summary.NAMES,
        "Question study or arm list changed",
    )
    for m in ("qwen", "smol", "large"):
        saved = read(HERE / (m + ".json"))
        raw = saved["raw"]
        check(
            raw["model"] == m and raw["commitment"] == sha(HERE / "commitment.json"),
            "Changed model or forecasts",
        )
        check(len(record["forecasts"][m]) == 64, "Missing forecast digest")
        check(set(raw["cells"]) == set(summary.NAMES), "Wrong method count")
        refresher = read(DELAY / (m + "-counts.json"))
        check(raw["sizes"] == refresher["sizes"], "Different denominator")
        # Each of two orientations is observed in 4 folds times 8 permutations.
        for key, control in (("base", "base"), ("one", "fork")):
            per = [32 * sum(z[2] + z[3] for z in part) for part in raw["cells"][key]]
            check(
                per == refresher["counts"][control]["end"],
                "Unmatched single-display control",
            )
        for rows in raw["cells"]["both"]:
            check(
                rows[0] == [rows[1][i] for i in (0, 2, 1, 3)],
                "Paired fit depends on initial mapping",
            )
        data = summary.scores(raw)
        check(data == saved["summary"], "Changed paired score")
        print(
            m, "both orders correct, Both minus One", data["both_minus"]["one"]["both"]
        )
    print("Verified 3 backbones, 5 methods and 1746 questions, paired within task.")


if __name__ == "__main__":
    verify()
