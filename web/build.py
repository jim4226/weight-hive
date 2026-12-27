"""Build the offline report from aggregate tables and scores using the standard library."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load(name):
    return json.loads(read(name))


def fraction(records, field="correct", divisor="total"):
    return sum(int(x[field]) for x in records) / sum(int(x[divisor]) for x in records)


def stage_scores(stage):
    selected = [
        r
        for r in rows(f"results/{stage}/scores.csv")
        if r.get("support", "384") == "384" and r.get("signal", "self") == "self"
    ]
    report = {}
    for method in dict.fromkeys(r["method"] for r in selected):
        group = [r for r in selected if r["method"] == method]
        report[method] = [fraction(group), fraction(group, "control_correct", "control_total")]
    return report


def changed_cases():
    intents = list(dict.fromkeys(r["intent"] for r in rows("results/intent/intents.csv")))
    if len(intents) != 20:
        raise ValueError("Unexpected intent count")
    cases = {"fixed": [], "broke": [], "labels": intents}
    for r in rows("results/calibrated/predictions.csv"):
        if r["signal"] != "self" or int(r["target"]) >= 16:
            continue
        before = r["target"] == r["caller"]
        after = r["target"] == r["hive"]
        if before != after:
            cases["fixed" if after else "broke"].append(
                [int(r[k]) for k in ("seed", "row", "target", "caller", "hive", "shared16")]
            )
    if not cases["fixed"] or not cases["broke"]:
        raise ValueError("Missing paired cases")
    return cases


def per_label():
    """Report net changes as well as the two directions of a changed decision."""
    meta = load("results/coverage/summary.json")["runs"]
    grid = {
        n: [
            [
                dict(name=s.replace("_", " "), base=0, fixes=0, losses=0, total=0)
                for s in block["labels"][:16]
            ]
            for block in meta
        ]
        for n in ("96", "384")
    }
    for r in rows("results/coverage/predictions.csv"):
        if int(r["target"]) >= 16:
            continue
        record = grid[r["support"]][int(r["menu"]) - 1][int(r["target"])]
        before, after = r["frozen"] == r["target"], r["confirmed"] == r["target"]
        record["total"] += 1
        record["base"] += int(before)
        record["fixes"] += int(after and not before)
        record["losses"] += int(before and not after)
    if any(item["total"] != 150 for unit in grid.values() for block in unit for item in block):
        raise ValueError("Every active intent needs 30 questions across five training draws")
    return grid


def progress(corpus):
    """Pre-feedback answers, aggregated strictly within 32-item training blocks."""
    policies = ("frozen", "trust", "confirmed")
    blocks = [dict.fromkeys(policies, 0) for _ in range(12)]
    counts = [dict.fromkeys(policies, 0) for _ in range(12)]
    if corpus == "clinc":
        for row in rows("results/coverage/feedback.csv"):
            k = row["method"]
            if k in policies:
                i = int(row["through"]) // 32 - 1
                blocks[i][k] += int(row["correct"])
                counts[i][k] += int(row["count"])
        expected = 800
    elif corpus == "massive":
        for row in rows("results/replication/streams.csv"):
            i = int(row["position"]) // 32
            for k in policies:
                blocks[i][k] += int(row[k] == row["target"])
                counts[i][k] += 1
        expected = 480
    else:
        raise ValueError("Unknown corpus")
    if (
        any(n != expected for cell in counts for n in cell.values())
        or len(set(blocks[0].values())) != 1
    ):
        raise ValueError("Unmatched training blocks")
    return {"blocks": blocks, "per_block": expected}


def feedback(corpus):
    with (ROOT / "stress" / (corpus + ".tsv")).open(encoding="utf8", newline="") as f:
        entries = [r for r in csv.DictReader(f, delimiter="\t") if r["menu"] == "all"]
    if len(entries) != 14 or [r["policy"] for r in entries[:2]] != ["frozen", "trust"]:
        raise ValueError("Missing comparison policy")
    return {
        "progress": progress(corpus),
        "frozen": float(entries[0]["macro_pct"]) / 100,
        "trust": float(entries[1]["macro_pct"]) / 100,
        "cells": [
            dict(
                coverage=float(r["coverage"]),
                error=float(r["flip"]),
                macro=float(r["macro_pct"]) / 100,
                micro=float(r["micro_pct"]) / 100,
                controls=float(r["controls_pct"]) / 100,
                writes=float(r["writes"]),
                low=float(r["mask_low_pct"]) / 100,
                high=float(r["mask_high_pct"]) / 100,
                passed=bool(int(r["two_points"])),
            )
            for r in entries[2:]
        ],
    }


def tool_detail():
    counts = []
    for raw in rows("results/oncall/tools.csv"):
        counts.append(
            {k: int(raw[k]) for k in ["first", "second", "born", "uses", "edits"]}
            | {"calls": 0, "fixed": 0, "broken": 0}
        )
    for r in rows("results/oncall/predictions.csv"):
        if int(r["slot"]) < 0 or r["memory"] != r["runner"]:
            continue
        item = counts[int(r["slot"])]
        item["calls"] += 1
        item["fixed"] += int(r["caller"] != r["target"] == r["writer"])
        item["broken"] += int(r["writer"] != r["target"] == r["caller"])
    return counts


def choice_panel():
    """Project the raw letter data into per-row outcomes for the offline controls."""
    base = "results/choice/"
    info = load(base + "summary.json")
    logits = {
        (int(r["order"]), int(r["row"])): tuple(float(r["s" + str(k)]) for k in range(17))
        for r in rows(base + "logits.csv")
    }
    calls = {
        (int(r["row"]), int(r["slot"])): (int(r["unedited"]), int(r["edited"]))
        for r in rows(base + "calls.csv")
    }
    pairs = [tuple(int(r[k]) for k in ["first", "second"]) for r in rows("results/oncall/tools.csv")]
    bank = {k for pair in pairs for k in pair}
    fields = ["raw0", "raw1", "cal0", "cal1", "average", "agree", "checked", "unedited"]
    totals = {k: dict.fromkeys(info["methods"][k], 0) for k in fields}
    trails = []

    def best(xs):
        return max(range(17), key=xs.__getitem__)

    for r in rows(base + "predictions.csv"):
        i, y, c, runner, v = [int(r[k]) for k in ("row", "target", "caller", "runner", "memory")]
        a, b = [logits[o, i] for o in (0, 1)]
        x, z = [[n - m for n, m in zip(logits[o, i], logits[o, -1], strict=True)] for o in (0, 1)]
        top = best(x) if best(x) == best(z) else 16
        gate = top if top != 16 and set(pairs[top]) == {c, runner} and v == runner else 16
        picks = [
            best(a),
            best(b),
            best(x),
            best(z),
            best([f + g for f, g in zip(x, z, strict=True)]),
            top,
            gate,
            top,
        ]
        outputs = []
        for key, k in zip(fields, picks, strict=True):
            hit = k != 16
            answer = calls[i, k][int(key != "unedited")] if hit else c
            outputs.append(answer)
            t = totals[key]
            t["calls"] += int(hit)
            t["contains"] += int(hit and y in pairs[k])
            t["repairable"] += int(hit and y in pairs[k] and y != c)
            t["outside"] += int(hit and y not in bank)
            t["correct"] += int(answer == y)
            t["fixed"] += int(answer == y != c)
            t["broken"] += int(answer != y == c)
        trails.append([i, y, c, picks, outputs])
    if any(totals[k] != info["methods"][k] for k in fields) or len(trails) != info["cases"]:
        raise ValueError("Tool choice display differs from recorded counts.")
    return dict(info=info, fields=fields, trails=trails, pairs=pairs)


def collect(preview=False):
    stream = {k: v["repeat"] / 100 for k, v in load("stream/fair_results.json")["means"].items()}
    micro = {k: v["mean"] for k, v in load("micro/results.json")["rmse"].items()}
    micro["linear"] = load("micro/linear-results.json")["mean"]
    transfer = load("transfer/results.json")["runs"]
    recall = load("recall/results.json")["runs"]
    report = dict(
        stream=stream,
        micro=micro,
        transfer={
            k: mean(r["rmse"]["after_A"][k]["A"] for r in transfer)
            for k in ["persistent", "reset", "linear", "slope"]
        },
        recall={
            k: [mean(r["methods"][k][t] for r in recall) for t in ("first", "first_eight")]
            for k in ("single", "recall", "slope_recall")
        },
        field=load("field/results.json")["mean_balanced_accuracy_pct"],
        history=load("field/returning/results.json"),
        language={p: stage_scores(p) for p in ("intent", "calibrated", "online", "heads")},
        pairs=changed_cases(),
        episode=load("web/episode.json"),
    )
    if not preview or (ROOT / "results/coverage/summary.json").exists():
        report["per_label"] = per_label()
        report["coverage"] = load("results/coverage/summary.json")["summary"]
        report["blocked"] = sum(
            int(r["active_blocked_correct"])
            for r in rows("results/coverage/scores.csv")
            if r["support"] == "384" and r["method"] == "bypass"
        )
    if not preview or (ROOT / "results/context/summary.json").exists():
        report["direct"] = {
            "summary": load("results/direct/summary.json"),
            "diagnostic": load("results/direct/diagnostic.json"),
            "context": load("results/context/summary.json")["accuracy"]["context"],
            "pairs": rows("results/direct/tasks.csv"),
            "rounds": rows("results/direct/rounds.csv"),
        }
    if not preview or (ROOT / "results/routing/summary.json").exists():
        report["routes"] = load("results/routing/summary.json")
    if not preview or (ROOT / "results/collector/summary.json").exists():
        report["replication"] = load("results/replication/summary.json")["summary"]
        report["collector"] = load("results/collector/summary.json")["summary"]
    if not preview or (ROOT / "results/oncall/summary.json").exists():
        report["oncall"] = load("results/oncall/summary.json")
        report["oncall"]["details"] = tool_detail()
    if not preview or (ROOT / "results/capacity/summary.json").exists():
        report["budget"] = load("results/capacity/summary.json")
    if not preview or (ROOT / "results/choice/summary.json").exists():
        report["decision"] = choice_panel()
    if not preview or (ROOT / "results/rejection/summary.json").exists():
        report["rejection"] = load("results/rejection/summary.json")
    if not preview or (ROOT / "results/reserve/summary.json").exists():
        report["ridge"] = load("results/ridge/summary.json")
        report["reserve"] = load("results/reserve/summary.json")
    report["feedback"] = {
        k: feedback(k)
        for k in ("clinc", "massive")
        if not preview or (ROOT / "stress" / (k + ".tsv")).exists()
    }
    return report


def render(preview=False):
    template = read("web/report.html")
    parts = {
        "STYLES": read("web/styles.css"),
        "ENGINE": read("web/engine.js"),
        "APP": read("web/report.js"),
        "DATA": json.dumps(collect(preview), allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    }
    for key, payload in parts.items():
        marker = "%%" + key + "%%"
        if template.count(marker) != 1:
            raise ValueError(f"Missing or duplicate template key {key}")
        template = template.replace(marker, payload.rstrip())
    return template.encode("utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs/lab.html")
    p.add_argument("--preview", action="store_true", help="omit pending language coverage")
    p.add_argument("--check", action="store_true", help="fail if the built report is stale")
    opts = p.parse_args()
    if opts.preview and opts.out.resolve() == ROOT / "docs/lab.html":
        p.error("preview requires a separate --out")
    output = render(opts.preview)
    if opts.check:
        if output != opts.out.read_bytes():
            raise SystemExit("report differs from current results")
    else:
        opts.out.write_bytes(output)
    print(f"{len(output):,} bytes · {opts.out.name}")
