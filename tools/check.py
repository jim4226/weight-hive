"""Local regression checks. Does not fetch data or load the Qwen checkpoint."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ENV = dict(
    os.environ,
    USE_TF="0",
    USE_FLAX="0",
    PYTHONUTF8="1",
    PYTHONDONTWRITEBYTECODE="1",
    HF_HUB_OFFLINE="1",
    PYTHONPATH=str(ROOT),
    OPENBLAS_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OMP_NUM_THREADS="2",
    TOKENIZERS_PARALLELISM="false",
)


def run(*args, folder=".", exe=sys.executable):
    print("->", folder, " ".join(args), flush=True)
    subprocess.run([exe, *args], cwd=ROOT / folder, env=ENV, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true", help="skip result and report checks")
    opts = parser.parse_args()
    run("-m", "unittest", "discover", "-s", "tests")
    for folder, mod in [
        ("micro", "test_experiment"),
        ("stream", "test_stream"),
        ("stream", "test_fair"),
        ("field", "test_study"),
    ]:
        run("-m", "unittest", mod, folder=folder)
    run(
        "-m",
        "unittest",
        "stress.test_study",
        "transfer.test_experiment",
        "transfercase.test_study",
        "recall.test_experiment",
        "field.returning.test_returning",
    )
    if not opts.code_only:
        run("-I", "-S", "tools/audit_scores.py")
        run("-I", "-S", "tools/audit_direct.py")
        run("-I", "-S", "tools/audit_replication.py")
        run("-I", "-S", "tools/audit_routing.py")
        run("-I", "-S", "tools/audit_oncall.py")
        run("-I", "-S", "tools/audit_capacity.py")
        run("-I", "-S", "tools/audit_choice.py")
        run("-I", "-S", "tools/audit_rejection.py")
        run("-I", "-S", "tools/audit_ridge.py")
        run("-I", "-S", "tools/audit_reserve.py")
        run("-I", "-S", "tools/audit_transfercase.py")
        run("-I", "-S", "tools/audit_scope.py")
        run("-I", "-S", "tools/audit_forwarding.py")
        run("-I", "-S", "tools/audit_speech.py")
        run("-I", "-S", "tools/audit_vote.py")
        run("-I", "-S", "tools/audit_enumeration.py")
        run("-I", "-S", "tools/audit_retention.py")
        run("-I", "-S", "tools/audit_refinement.py")
        run("-I", "-S", "tools/audit_curvature.py")
        run("-I", "-S", "tools/audit_prose.py")
        run("-I", "-S", "tools/audit_reader.py")
        run("-I", "-S", "tools/audit_reader_refit.py")
        run("-I", "-S", "tools/audit_placement.py")
        run("-I", "-S", "tools/audit_timing.py")
        run("-I", "-S", "tools/audit_speed.py")
        run("-I", "-S", "tools/audit_context.py")
        run("-I", "-S", "tools/audit_articles.py")
        run("-I", "-S", "tools/audit_blind.py")
        run("-I", "-S", "tools/audit_blind_timing.py")
        run("-I", "-S", "tools/audit_reuse.py")
        run("-I", "-S", "tools/audit_service.py")
        run("-I", "-S", "tools/audit_dose.py")
        run("-I", "-S", "tools/audit_veto.py")
        run("-I", "-S", "tools/audit_streaming.py")
        run("-I", "-S", "tools/audit_handoff.py")
        run("-I", "-S", "tools/audit_metastep.py")
        run("-I", "-S", "tools/audit_pulse.py")
        run("-I", "-S", "tools/audit_single.py")
        run("-I", "-S", "tools/audit_relay.py")
        run("-I", "-S", "tools/audit_carry.py")
        run("-I", "-S", "tools/audit_dispatch.py")
        run("-I", "-S", "tools/audit_interval.py")
        run("-I", "-S", "tools/audit_prospect.py")
        run("-I", "-S", "tools/audit_beyond.py")
        run("-I", "-S", "tools/audit_probation.py")
        run("-I", "-S", "tools/audit_gateluck.py")
        run("-I", "-S", "tools/audit_swaptest.py")
        run("-I", "-S", "tools/audit_keyless.py")
        run("-I", "-S", "tools/audit_layoutcheck.py")
        run("-I", "-S", "tools/audit_fieldtest.py")
        run("-I", "-S", "tools/audit_paired.py")
        run("-I", "-S", "tools/verify_preprint.py", "--record-only")
        run("-m", "replaycheck.stats")
        run("-m", "replaycheck.reference_stats")
        run("-m", "replaycheck.branch_stats")
        run("-m", "replaycheck.explorer")
        run("-m", "replaycheck.walkthrough")
        run("paper/journal/verify_followup.py", ".")
        run("-B", "tools/verify_probation_runs.py", "--self-test")
        run("-I", "-S", "paper/spelling.py")
        run("-I", "-S", "paper/domain_match.py", "--check")
        run("-I", "-S", "paper/reversals.py", "--check")
        run("-I", "-S", "paper/export.py", "--check")
        run("-I", "-S", "paper/explorer.py", "--check")
        run("-I", "-S", "web/budget.py", "--check")
        run("-I", "-S", "web/veto.py", "--check")
        run("-I", "-S", "web/learn.py", "--check")
        run("-I", "-S", "web/shelf.py", "--check")
        run("-I", "-S", "web/blind.py", "--check")
        run("-I", "-S", "web/read.py", "--check")
        run("-I", "-S", "web/write.py", "--check")
        run("-I", "-S", "web/decision.py", "--check")
        run("-I", "-S", "web/placement.py", "--check")
        run("stream/verify.py")
        run("-I", "-S", "web/build.py", "--check")
    node = shutil.which("node")
    if node:
        run("web/engine.test.cjs", exe=node)
        if not opts.code_only:
            run("web/write.test.cjs", exe=node)
            run("web/read.test.cjs", exe=node)
            run("web/shelf.test.cjs", exe=node)
            run("web/veto.test.cjs", exe=node)
            run("web/learn.test.cjs", exe=node)
            run("web/budget.test.cjs", exe=node)
    else:
        print("Browser replay test skipped because Node is unavailable.")
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
