"""Generate the exact-subset and leave-one-family-out table from the audit."""

import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path


def lines(data):
    if (data["capacity"], data["families"], data["subset"], data["combinations"]) != (
            8, 37, 30, comb(37, 30)):
        raise ValueError("Unexpected bank or subset")
    yield r"\begin{table}[ht]\centering\small"
    yield (r"\caption{Ranked minus uniform retention with eight slots, in points. "
           r"Exact averages over all groups of thirty and orders within them. "
           r"Ranges show how the exact mean changes when one family is omitted "
           r"and the calculation repeated on the other 36. These ranges are "
           r"sensitivity checks, not confidence intervals.}")
    yield r"\label{tab:subsets}\begin{tabular}{lrrrr}\toprule"
    yield r"& \multicolumn{2}{c}{Fitted letters} & \multicolumn{2}{c}{Reversed letters}\\"
    yield r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
    yield r"Model & Exact & Omit one & Exact & Omit one\\\midrule"
    for name, model in [("Qwen 1.5B", "large"), ("Qwen 0.5B", "qwen"), ("SmolLM2 360M", "smol")]:
        row = [name]
        for col in ("fitted", "reversed"):
            v = data["models"][model][col]
            delta = float(Fraction(*v["fraction"]))
            omitted = v["drop_one"]
            lo, hi = min(omitted), max(omitted)
            if (len(omitted) != 37 or abs(delta-v["difference"]) > 5.e-9
                    or lo != v["low"] or hi != v["high"]):
                raise ValueError("Invalid subset record")
            row.extend((f"${delta:+.2f}$", f"$[{lo:+.2f}, {hi:+.2f}]$"))
        yield " & ".join(row) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = json.loads((args.repo / "results/replaycheck/capacity-sensitivity.json").read_bytes())
    content = ("\n".join(lines(result)) + "\n").encode()
    table = args.repo / "paper/journal/inclusion-data.tex"
    if args.write:
        table.write_bytes(content)
    if table.read_bytes() != content:
        raise ValueError("Unexpected subset table")
    print("Exact budget comparisons match the sensitivity record")
