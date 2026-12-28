"""Recompute keyless retrieval results and verify both independent controls offline."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from keyless import report
from keyless.report import check

PIN = "687cafdcd4d0bf58cc719919e97016e6f503bcd09a812fdaddc547e8b4ed0904"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_files(root, files, required):
    check(set(required) <= set(files), "Missing registered files")
    for name, digest in files.items():
        path = (root / name).resolve()
        check(
            not Path(name).is_absolute() and path.is_relative_to(root) and sha(path) == digest,
            "Changed input " + name,
        )


def check_forecasts(folder):
    record = read(folder / "commitment.json")
    hashes = record["forecasts"]
    check(
        record["protocol"] == sha(folder / "protocol.json")
        and set(hashes) == set(report.MODELS)
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()),
        "Changed protocol or missing forecasts",
    )
    return sha(folder / "commitment.json")


def controls(raw, swap):
    """Swaptest cells encode (first correct, reversed correct) as 00, 01, 10, 11."""
    check(raw["sizes"] == swap["sizes"], "Unmatched task widths")
    for method, index in (("base", 0), ("both", 1)):
        for row, w, pair in zip(raw["rows"], raw["sizes"], swap["cells"][method], strict=True):
            check(
                len(pair) == 2
                and all(
                    len(c) == 4 and all(type(v) is int and v >= 0 for v in c) and sum(c) == w
                    for c in pair
                )
                and pair[0] == [pair[1][i] for i in (0, 2, 1, 3)],
                "Invalid display control",
            )
            # Eight panel and 32 return observations of each display per question.
            hits = sum(c[2] + c[3] for c in pair)
            check(row["return"][index][0] == 32 * hits, "Unmatched " + method + " return")
            if method == "base":
                check(
                    all(group[0][0] == 8 * hits for group in row["new"]),
                    "Unmatched frozen panel",
                )


def verify(root=ROOT, pin=PIN):
    here, prior = root / "results/keyless", root / "results/swaptest"
    release = here / "release.json"
    check(sha(release) == pin, "Untrusted release")
    lock = read(release)
    check(lock["version"] == "WH-keyless-1", "Different release")
    required = {"results/keyless/protocol.json", "results/keyless/commitment.json"}
    for m in report.MODELS:
        required.update([f"results/keyless/{m}.json", f"results/swaptest/{m}.json"])
    verify_files(root, lock["files"], required)
    spec = read(here / "protocol.json")
    verify_files(
        root,
        spec["files"],
        ["keyless/" + f for f in ("__init__.py", "plan.md", "select.py", "run.py", "report.py")],
    )
    check(
        spec["swaptest"] == sha(prior / "protocol.json") and tuple(spec["methods"]) == report.NAMES,
        "Different controls or methods",
    )
    commitment, earlier = check_forecasts(here), check_forecasts(prior)
    body = None
    for m in report.MODELS:
        saved = read(here / (m + ".json"))
        raw = saved["raw"]
        swap = read(prior / (m + ".json"))["raw"]
        check(
            raw["model"] == swap["model"] == m
            and raw["commitment"] == commitment
            and swap["commitment"] == earlier,
            "Different model or commitment",
        )
        summary = report.scores(raw)
        check(summary == saved["summary"], "Changed score or task interval")
        controls(raw, swap)
        # Only the classifier depends on the backbone in the text-only control.
        routes = [
            cell[1:]
            for row in raw["rows"]
            for group in (*row["new"], row["return"])
            for cell in group[4:]
        ]
        check(body is None or body == routes, "Body retrieval changed with the model")
        body = routes
        gate = summary["methods"]["gate"]
        print(
            m, "gate minus base on new tasks", gate["new_vs_base"], "return", gate["return_vs_base"]
        )
    print("Verified six methods on three models and 1,746 questions from public counts.")


if __name__ == "__main__":
    verify()
