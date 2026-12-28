"""Check the hardware spot checks and render the cost and readback table."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_cost import check  # noqa: E402


def verify_layout(repo):
    root = repo / "results/replaycheck"
    source = (root / "large-physical.json").read_bytes()
    proof = json.loads((root / "large-matched.json").read_bytes())
    program = (repo / "replaycheck/matched.py").read_bytes()
    if (proof["source"] != hashlib.sha256(source).hexdigest()
            or proof["code"] != hashlib.sha256(program).hexdigest()
            or proof["capture_batch"] != 12 or proof["model"] != "large"):
        raise ValueError("Matched comparison changed source or execution")
    rows = changes = 0
    for original, repeat in zip(json.loads(source)["checks"], proof["observations"], strict=True):
        for k in ("installs", "restores", "changed_installs", "max_changed_weights"):
            if original[k] != repeat[k]:
                raise ValueError("Different installation sample")
        if (repeat["rows"] != original["answer_check"]["archived_rows"]
                or not 0 <= repeat["max_margin_error"] <= 1.28e-5 or repeat["changed"] != 0):
            raise ValueError("Original-batch comparison disagrees with text")
        rows += repeat["rows"]
        changes += original["answer_check"]["archived_disagreements"]
    if rows != 256 or changes != 5:
        raise ValueError("Readback counts differ from paper")


def table(root):
    yield r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{4.4pt}"
    yield (r"\caption{GPU work for the three live policies combined and a separate check "
           r"with the weight changes installed. Batches are cache misses for menus of six "
           r"prompts. The next column counts sampled offers. Fractions count disagreements "
           r"over comparisons. Answers use the archived binary decisions. Digits use the "
           r"individual menu argmax. Votes combine twelve prompts. Actions include the veto.}")
    yield r"\label{tab:readback}\begin{tabular}{lrrrrrr}\toprule"
    yield r"Model & Batches & Offers & Answers & Digits & Votes & Actions \\\midrule"
    for model, label in (("large", "Qwen 1.5B"), ("qwen", "Qwen 0.5B"), ("smol", "SmolLM2 360M")):
        values = check(model, root)
        proof = json.loads((root / f"{model}-physical.json").read_bytes())
        for trial in proof["checks"]:
            ab = trial["answer_check"]
            if ab["replay_disagreements"] or ab["archived_disagreements"] != ab["disagreements"]:
                raise ValueError("Recomputed and archived A/B answers disagree")
            for q in (trial["max_logit_difference"], ab["max_margin_error"]):
                if not math.isfinite(q) or q < 0:
                    raise ValueError("Bad readback comparison")
        row = [label, f"{values['batch_misses']:,}", str(values["selected"])]
        for a, b in (("archived_disagreements", "archived_rows"), ("wrong_digit", "digits"),
                     ("menu_mismatch", "selected"), ("deployed_mismatch", "selected")):
            if not (0 <= values[a] <= values[b]):
                raise ValueError("Impossible mismatch count")
            row.append(f"{values[a]}/{values[b]}")
        yield " & ".join(row) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify_layout(args.repository)
    output = HERE / "hardware-data.tex"
    payload = ("\n".join(table(args.repository / "results" / "replaycheck")) + "\n").encode()
    if args.write:
        output.write_bytes(payload)
    if output.read_bytes() != payload:
        raise ValueError("Recompute the readback table")
    print("Hardware table matches archived measurements")


if __name__ == "__main__":
    main()
