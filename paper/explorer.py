"""Build an offline decision reader from the three public aggregate reports."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from prospect import analysis, plan  # noqa: E402

TEMPLATE = HERE / "explorer.html"
OUTPUT = ROOT / "docs" / "test-and-fork.html"
MARKER = "__WEIGHT_HIVE_REPORTS__"
MODELS = (*plan.MODELS, "large")
CHECKED = plan.TRAJECTORIES.index("checked")
GROUP_NAMES = {
    "argkp": "ArgKP",
    "atomic": "ATOMIC",
    "bard": "BARD",
    "bless": "BLESS",
    "boolq": "BoolQ",
    "cls": "CLS",
    "cod3s": "COD3S",
    "dailydialog": "DailyDialog",
    "disfl_qa": "Disfl-QA",
    "doqa": "DoQA",
    "ethos": "ETHOS",
    "financial_phrasebank": "Financial PhraseBank",
    "grailqa": "GrailQA",
    "haspart_kb": "HasPart KB",
    "hope_edi": "Hope EDI",
    "iirc": "IIRC",
    "multi_woz_v22": "MultiWOZ 2.2",
    "ohsumed": "OHSUMED",
    "pubmed_qa": "PubMedQA",
    "ruletaker": "RuleTaker",
    "sbic": "SBIC",
    "schema_guided_dstc8": "Schema Guided DSTC8",
    "scifact": "SciFact",
    "scitail": "SciTail",
    "semeval_2020_task4": "SemEval 2020 Task 4",
    "senteval": "SentEval",
    "sherliic": "SherLIiC",
    "smcalflow": "SMCalFlow",
    "snli": "SNLI",
    "spolin": "SPOLIN",
    "squad2.0": "SQuAD 2.0",
    "timetravel": "TimeTravel",
    "tweetqa": "TweetQA",
    "winomt": "WinoMT",
    "wiqa": "WIQA",
    "wsc_fiexed": "WSC Fixed",
    "x_csr": "X-CSR",
}


def labels():
    """Use the published catalog fields only. Preserve NI numbers including leading zeros."""
    manifest = json.loads((ROOT / plan.PUBLIC / "tasks.json").read_bytes())
    if manifest["dev"] != plan.STUDY[0] or len(manifest["tasks"]) != plan.STUDY[-1] + 1:
        raise ValueError("Unexpected task manifest")
    result = []
    for i in plan.STUDY:
        task = manifest["tasks"][i]
        match = re.match(r"^task([0-9]+)_", task["name"])
        if not match:
            raise ValueError("Missing Natural Instructions task number")
        key = task["group"]
        group = GROUP_NAMES.get(key, key.replace("_", " ").title())
        result.append([task["category"], group, match[1]])
    return result


def compact(folder, name):
    """Validate the complete reports but carry only displayed counts into the browser."""
    counts, probes = analysis.read(folder, name)
    stats = json.loads((folder / f"{name}-stats.json").read_bytes())
    expected = "synthetic" if name == "test" else name
    if counts["model"] != expected or analysis.aggregate(counts, probes) != stats:
        raise ValueError(f"Changed model or summary for {name}")
    fresh, _, end, _ = analysis.collect_scores(counts)
    baseline = fresh["checked"][0]
    changes = [
        [base, new - base, old - base]
        for base, new, old in zip(baseline, fresh["checked"][-1], end["checked"], strict=True)
    ]
    rows = []
    for run, log in zip(counts["runs"], probes["runs"], strict=True):
        before, immediate, final, reverse, both = run["old"][CHECKED]
        rows.append(
            [
                [*decision, *effects, pre, post, last, swapped, twice]
                for decision, effects, pre, post, last, swapped, twice in zip(
                    log["decisions"][CHECKED], run["effects"], before, immediate,
                    final, reverse, both, strict=True
                )
            ]
        )
    return {
        "new": stats["new"],
        "final": stats["final"],
        "changes": analysis.rounded(changes),
        "newChange": stats["contrasts"]["new checked - base"],
        "returnChange": stats["contrasts"]["old checked - base"],
        "moves": stats["decisions"]["checked"]["kept"],
        "vetoed": stats["decisions"]["checked"]["vetoed"],
        "rows": rows,
    }


def render(folder, synthetic=False):
    if synthetic:
        # Exercise the full layout and model controls with one prominently marked toy fixture.
        fixture = compact(folder, "test")
        models = dict.fromkeys(MODELS, fixture)
    else:
        models = {name: compact(folder, name) for name in MODELS}
    report = {
        "synthetic": synthetic,
        "models": models,
        "schedule": list(plan.runs()),
        "tasks": plan.STUDY,
        "labels": None if synthetic else labels(),
        "checks": plan.CHECKS,
        "n": plan.N,
    }
    raw = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf8")
    if template.count(MARKER) != 1:
        raise ValueError("Expected a single data placeholder")
    return template.replace(MARKER, raw.replace("<", "\\u003c")).encode("utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ROOT / plan.PUBLIC)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--check", action="store_true", help="Compare with an existing offline file")
    cli.add_argument("--synthetic", action="store_true", help="Use test-*.json outside the repo")
    args = cli.parse_args()
    if args.synthetic and any(p.resolve().is_relative_to(ROOT) for p in (args.output, args.folder)):
        cli.error("Choose an external fixture folder and external output for synthetic checks")
    page = render(args.folder, args.synthetic)
    if args.check:
        if page != args.output.read_bytes():
            raise SystemExit("Offline reader differs from the supplied reports")
        print("Verified", args.output, len(page), "bytes")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(page)
        print("Built", args.output, len(page), "bytes")


if __name__ == "__main__":
    main()
