"""Audit the two-study preprint without model weights or third-party dependencies.

This checks the committed trace, aggregate replay, TeX tables and covered files.
For resampling and a second reconstruction use paper/journal/verify_followup.py.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "paper/journal/digests.json"


def check_files():
    report = json.loads(TABLE.read_bytes())
    files = report["files"]
    if report["version"] != 2 or not {
        "CITATION.cff",
        "docs/check-exposure.html",
        "docs/check-exposure.md",
        "docs/replay-example.png",
        "docs/retention-budget.png",
        "results/replaycheck/lock.json",
        "results/replaycheck/commitment.json",
        "results/replaycheck/summary.json",
        "paper/digests.json",
        "paper/weight-hive.pdf",
        "paper/journal/main.tex",
        "paper/journal/verify_followup.py",
        "paper/journal/verify_from_predictions.py",
        "tests/test_prediction_audit.py",
        "tests/test_transfer_intervals.py",
        "results/replaycheck/trajectories.json",
        "replaycheck/verify.py",
        "replaycheck/play.py",
        "results/replaycheck/reference-commitment.json",
        "results/replaycheck/references.json",
        "results/replaycheck/reference-intervals.json",
        "replaycheck/reference.py",
        "tests/test_reference.py",
        "tests/test_inclusion.py",
        "replaycheck/inclusion.py",
        "results/replaycheck/capacity-sensitivity.json",
        "results/replaycheck/capacity-by-family.csv",
        "results/replaycheck/order-precision.json",
        "replaycheck/exact_order.py",
        "paper/journal/inclusion-data.tex",
        "paper/journal/update_inclusion.py",
        "replaycheck/branching.py",
        "replaycheck/FALLBACK.md",
        "replaycheck/branch_audit.py",
        "replaycheck/branch_stats.py",
        "replaycheck/matched.py",
        "tests/test_fallback.py",
        "tests/test_branch_audit.py",
        "results/replaycheck/fallback-commitment.json",
        "results/replaycheck/fallback-decisions.json.gz",
        "results/replaycheck/fallback-counts.json.gz",
        "results/replaycheck/fallback.json",
        "results/replaycheck/large-matched.json",
        "paper/journal/fallback-data.tex",
        "paper/journal/fallback.tex",
        "paper/journal/prospective-results.tex",
        "paper/journal/reference-findings.tex",
    } <= files.keys():
        raise ValueError("Incomplete version 2 file list")
    for name, expected in files.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Changed journal artifact " + name)
    pdf = (ROOT / "paper/weight-hive.pdf").read_bytes()
    if not pdf.startswith(b"%PDF-") or not pdf.rstrip().endswith(b"%%EOF"):
        raise ValueError("Truncated version 2 preprint")
    print("Version 2.", len(files), "digests match. PDF SHA-256", files["paper/weight-hive.pdf"])


def run(*args, quiet=False):
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", *args],
        cwd=ROOT, check=True, stdout=subprocess.DEVNULL if quiet else None,
    )


def main():
    check_files()
    run("paper/journal/verify_discovery.py", ".", quiet=True)
    run("paper/journal/update_tables.py", ".")
    run("paper/journal/update_prospective.py", ".")
    run("paper/journal/update_redraw.py", ".")
    run("paper/journal/update_reference.py", ".")
    run("paper/journal/update_hardware.py", ".")
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import branch_audit as a; a.main()", quiet=True)
    run("paper/journal/update_fallback.py", ".")
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import inclusion; inclusion.main()")
    run("paper/journal/update_inclusion.py", ".")
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import exact_order; exact_order.main()")
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import reference_audit as a; a.publish(a.d.OUT)")
    run("paper/journal/verify_cost.py", ".", quiet=True)
    run("replaycheck/trajectory.py", quiet=True)
    # -I does not add the script's directory to sys.path. Import only from this checkout.
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import verify; verify.main()")
    run("-c", "import sys; sys.path.insert(0,'.'); from replaycheck import redraw; redraw.main()")
    print("Discovery decomposition and replay decisions match. No new inference performed.")


if __name__ == "__main__":
    main()
