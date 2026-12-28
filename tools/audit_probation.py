"""Recompute new-question measurements and check aggregation. Python 3.11 stdlib."""

import hashlib
import json
from pathlib import Path
import sys
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from probation import stats  # noqa: E402
from prospect import plan  # noqa: E402

HERE = ROOT / "results/probation"
PIN = "c9418128b12b8f3c2dae5c95a315aa7a723ce4078c0fcf1987cbddba59e29b24"
N = 80
MODELS = ("qwen", "smol", "large")


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashed(obj):
    line = (
        json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    return hashlib.sha256(line.encode("utf8")).hexdigest()


def record(path):
    return json.loads(path.read_bytes())


def verify_files(files):
    for name, digest in files.items():
        path = ROOT / name
        check(
            path.resolve().is_relative_to(ROOT) and sha(path) == digest,
            "Changed input " + name,
        )


def compare(a, b):
    return abs(a - b) < 1e-6


def accounts(model, data, sizes, summary):
    moves = data["movements"]
    check(tuple(sizes) == tuple(data["sizes"]), "Fresh counts changed")
    check(set(moves) == set(stats.POLICIES), "Policy mismatch")
    primary = record(ROOT / "results/prospect" / (model + "-stats.json"))["decisions"][
        "checked"
    ]
    for policy, x in moves.items():
        check(
            all(type(v) is int and 0 <= v <= 44 * N for v in x.values()),
            "Decision out of range",
        )
        check(x["kept"] + x["shared"] + x["saved"] == 44 * N, "Missing decision")
        check(x["served"] <= min(16 * N, x["saved"]), "Invalid bank cap")
        if policy == "checked":
            check(
                [x["kept"], x["shared"], x["saved"]] == primary["kept"],
                "Different starting study",
            )
        if policy in ("private", "base", "fork", "local48"):
            check(x["shared"] == 0, "Unexpected shared writes")
        if policy in ("student", "future", "wait", "probation", "count"):
            check(x["shared"] == x["admitted"] <= x["eligible"] <= 43 * N, "Admissions")
            check(
                x["pending"] <= N
                and x["saved"] >= x["eligible"] - x["admitted"] + x["pending"],
                "Saved copies",
            )
        if policy == "wait":
            check(x["admitted"] == x["eligible"], "Wait control rejected a write")
            other = moves["rescue"]
            check(
                x["kept"] == other["kept"]
                and x["saved"] - x["pending"] == other["saved"]
                and x["shared"] + x["pending"] == other["shared"],
                "Delay comparison",
            )
        if policy == "fork":
            check(x["saved"] == 44 * N and x["served"] == 16 * N, "Specialist control")
        if policy == "base":
            check(x["kept"] == 44 * N, "Baseline changed")
        row = data["counts"][policy]
        table = summary["results"][policy]
        for key, limit in (
            ("end", 64),
            ("first", 64),
            ("panel", 16),
            ("parent", 64),
            ("cap", 64),
        ):
            if key == "cap" and policy == "local48":
                continue
            series = [row[key]] if key != "panel" else row[key]
            ref = [table[key]] if key != "panel" else table[key]
            for values, target in zip(series, ref, strict=True):
                value = fmean(
                    100 * n / (w * limit)
                    for n, w in zip(values, sizes, strict=True)
                    if w
                )
                check(compare(value, target), "Incorrect accuracy")
        if policy in ("base", "fork", "private", "local48"):
            check(
                row["first"] == data["counts"]["base"]["first"]
                and row["parent"] == data["counts"]["base"]["end"],
                "Private writes on new tasks",
            )
    check(len(data["probation_shadow"]) == 80, "Expected 80 separate histories")
    for h in data["probation_shadow"]:
        check(
            all(len(row) == 12 and row[0] in (0, 1) for row in h), "Invalid diagnostic"
        )
    shadow = summary["diagnostic"]
    check(
        shadow["pending"] == moves["probation"]["eligible"]
        and shadow["shared"] == moves["probation"]["shared"],
        "Different set of admissions",
    )
    # Each endpoint change is the sum of that history's actual promotions.
    for i in range(55):
        when = i % 5
        position = i // 5
        visits = data["probation_shadow"][16 * when : 16 * (when + 1)]
        actual = sum(z[0] * z[position + 1] for h in visits for z in h)
        timeline = data["counts"]["probation"]["panel"]
        check(
            actual == timeline[-1][i] - timeline[0][i],
            "Admissions do not telescope by task",
        )


def verify():
    lock = HERE / "release.json"
    check(sha(lock) == PIN, "Untrusted release")
    verify_files(record(lock)["files"])
    protocol = record(HERE / "protocol.json")
    verify_files(protocol["files"])
    check(
        protocol["questions"] == sha(HERE / "questions.json")
        and protocol["schedule"] == hashed(list(plan.runs())),
        "Different sample or order",
    )
    check(
        protocol["study"] == sha(ROOT / "results/prospect/protocol.json")
        and protocol["scale"] == sha(ROOT / "results/prospect/scale.json"),
        "Different original study",
    )
    q = record(HERE / "questions.json")
    verify_files(q["source"]["files"])
    widths = [q["counts"].get(str(i), 0) for i in plan.STUDY]
    check(
        len(widths) == 55
        and sum(widths) == q["questions"] == 1746
        and q["retained"] == 55
        and q["prior_questions"] == 5760,
        "Different questions",
    )
    check(
        tuple(protocol["models"]) == MODELS
        and tuple(protocol["policies"]) == stats.POLICIES,
        "Different model or policy list",
    )
    digest = record(HERE / "commitment.json")
    check(digest["protocol"] == sha(HERE / "protocol.json"), "Changed protocol")
    for model in MODELS:
        forecast = digest["experiments"][model]
        check(
            len(forecast["hashes"]) == 80 and len(set(forecast["hashes"])) == 80,
            "Expected 80 distinct prediction records",
        )
        raw = record(HERE / (model + "-counts.json"))
        check(
            raw["forecasts"] == hashed(forecast)
            and raw["commitment"] == sha(HERE / "commitment.json")
            and raw["model"] == model,
            "Different commitment",
        )
        scores = record(HERE / (model + "-summary.json"))
        accounts(model, raw, widths, scores)
        check(stats.scores(raw) == scores, "Changed aggregate or uncertainty interval")
        print(
            model,
            "probation - wait on fresh held-out tasks",
            scores["contrasts"]["probation-wait"]["new"],
        )
    print(
        "Verified 1746 fresh questions by count, 240 paired runs, 11 arms and matched admission totals."
    )


if __name__ == "__main__":
    verify()
