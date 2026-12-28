"""Run every aggregate audit for the working paper. Python 3.11, no third-party packages."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from prospect import plan  # noqa: E402


def verify_example():
    path = ROOT / "results/prospect"
    catalog = json.loads((path / "tasks.json").read_bytes())["tasks"]
    result = json.loads((path / "qwen-counts.json").read_bytes())
    fold, seed, j, panel, order = next(plan.runs())
    if (fold, seed, j) != (0, 0, 0) or "tweetqa" not in catalog[order[2]]["name"]:
        raise ValueError("The example is from a different source")
    stage = result["runs"][0]["old"][plan.TRAJECTORIES.index("checked")]
    values = [x[2] for x in stage]
    if values != [26, 41, 41, 11, 4]:
        raise ValueError("Different memorization example")
    demo = json.loads((ROOT / "paper/example-output.json").read_bytes())
    main = json.loads((path / "qwen-probes.json").read_bytes())["runs"][0]
    attempts = main["decisions"][plan.TRAJECTORIES.index("checked")][:3]
    labels = ("before", "after", "reversed", "both")
    if (
        demo["tasks"] != list(order[:3])
        or demo["offers"] != attempts
        or demo["model"] != "Qwen/Qwen2.5-0.5B-Instruct"
        or demo["device"] != "cpu"
        or demo["precision"] != "float32"
        or demo["tweetqa"] != dict(zip(labels, (26, 41, 11, 4), strict=True))
    ):
        raise ValueError("Different CPU reproduction")
    writes = demo["writes"]
    if (
        writes["installs"] != writes["restores"]
        or writes["installs"] != 18
        or not 0 < writes["changed_installs"] <= writes["installs"]
        or not 0 < writes["max_changed_weights"] <= 896 * 4864
    ):
        raise ValueError("Unexpected CPU projection changes")
    print(
        "TweetQA, order 1, offer 3. Before, after, return, reversed, both right:",
        values,
    )


def check_votes():
    """Split agreement with a deterministic vote into ties and lower totals."""
    for model, expected in (
        ("qwen", [1655, 467, 1398]),
        ("smol", [2294, 500, 726]),
        ("large", [2665, 237, 618]),
    ):
        rows = json.loads((ROOT / f"results/prospect/{model}-probes.json").read_bytes())
        bins = [0, 0, 0]
        for run in rows["runs"]:
            for vote, _, old, new, past, alt, *_ in run["decisions"][
                plan.TRAJECTORIES.index("checked")
            ]:
                scores = [old + past, new + alt, new + past]
                high = max(scores)
                category = 2 if scores[vote] < high else int(vote != scores.index(high))
                bins[category] += 1
        if bins != expected or sum(bins) != 3520:
            raise ValueError("Different vote counts for " + model)
        print(model, "same, tied alternative, below maximum", bins)


def check_progress():
    """Do all four measured intervals rise within any one checked history?"""
    for model, higher in (("qwen", 43), ("smol", 41), ("large", 12)):
        path = ROOT / f"results/prospect/{model}-counts.json"
        pos = plan.TRAJECTORIES.index("checked")
        histories = [
            [sum(row) for row in r["panel"][pos]]
            for r in json.loads(path.read_bytes())["runs"]
        ]
        up = sum(row[-1] > row[0] for row in histories)
        rising = sum(all(x < y for x, y in zip(row, row[1:])) for row in histories)
        if (
            len(histories) != 80
            or any(len(row) != 5 for row in histories)
            or up != higher
            or rising
        ):
            raise ValueError("Different count of rising histories for " + model)
        print(model, "of 80 ending higher", up, "strictly rising", rising)


def check_citations():
    """All in-text keys must resolve to unique linked references."""
    import re

    folder = ROOT / "paper"
    lit = json.loads((folder / "references.json").read_bytes())
    keys = {e["key"] for e in lit}
    urls = {e["url"] for e in lit}
    sources = "\n".join(p.read_text(encoding="utf8") for p in folder.glob("*.typ"))
    groups = re.findall(r"#ref\(([^)]+)\)", sources)
    cited = {key for group in groups for key in re.findall(r'"([^"]+)"', group)}
    if keys != cited or len(lit) != len(keys) or len(lit) != len(urls):
        raise ValueError("Missing, duplicate or unreferenced paper")
    if any(not url.startswith("https://") for url in urls):
        raise ValueError("Unexpected literature URL")
    print(len(lit), "unique references linked by key")


def verify_paper():
    # Three v1 artifacts moved when the journal revision became the canonical PDF.
    # The published v1 paths and SHA-256 digests are preserved in digests.json.
    archive = {
        "paper/weight-hive.pdf": "paper/v1/weight-hive.pdf",
        "paper/build.py": "paper/v1/build.py.txt",
        "CITATION.cff": "paper/v1/CITATION.cff",
    }
    table = ROOT / "paper/digests.json"
    if not table.is_file():
        raise ValueError("No manuscript checksums available")
    files = json.loads(table.read_bytes())["files"]
    if len(files) != 67 or not archive.keys() <= files.keys():
        raise ValueError("Partial archive manifest")
    for name, sha in files.items():
        p = ROOT / archive.get(name, name)
        if (
            not p.resolve().is_relative_to(ROOT)
            or hashlib.sha256(p.read_bytes()).hexdigest() != sha
        ):
            raise ValueError("Changed manuscript artifact " + name)
    pdf = ROOT / archive["paper/weight-hive.pdf"]
    b = pdf.read_bytes()
    if (
        "paper/weight-hive.pdf" not in files
        or not b.startswith(b"%PDF-")
        or not b.rstrip().endswith(b"%%EOF")
    ):
        raise ValueError("PDF not covered or truncated")
    print(
        "Original 67 source and artifact digests match. Version 1 PDF SHA-256",
        hashlib.sha256(b).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record-only",
        action="store_true",
        help="Check manuscript files and its example, used after full CI",
    )
    args = parser.parse_args()
    if not args.record_only:
        for name in (
            "prospect",
            "beyond",
            "probation",
            "gateluck",
            "swaptest",
            "keyless",
            "layoutcheck",
            "fieldtest",
            "paired",
        ):
            subprocess.run(
                [sys.executable, "-I", "-S", "-O", f"tools/audit_{name}.py"],
                cwd=ROOT,
                check=True,
            )
        subprocess.run(
            [sys.executable, "-I", "-S", "-O", "paper/spelling.py"], cwd=ROOT, check=True
        )
        for script in ("export", "explorer", "reversals", "domain_match"):
            subprocess.run(
                [sys.executable, "-I", "-S", f"paper/{script}.py", "--check"],
                cwd=ROOT,
                check=True,
            )
    verify_example()
    check_votes()
    check_progress()
    check_citations()
    verify_paper()
    subprocess.run(
        [sys.executable, "-I", "-S", "tools/verify_journal.py"], cwd=ROOT, check=True
    )
    print(
        "Recorded aggregates and artifacts only. Independent inference needs the source tasks and checkpoints."
    )


if __name__ == "__main__":
    main()
