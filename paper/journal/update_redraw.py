"""Render the supplementary same-state calculations from the aggregate JSON."""

import argparse
import json
from pathlib import Path

GATES = {
    "actual_original": "Original, realized",
    "actual_exposed": "Exposed, realized",
    "fresh_original": "New random draw",
    "fresh_omit": "New draw, exposed only",
    "fresh_exposed": "New draw, balanced",
    "all_exposed_rows": "All exposed rows",
}
MODELS = {"large": "Qwen 1.5B", "qwen": "Qwen 0.5B", "smol": "SmolLM2 360M"}


def render(data):
    yield r"\begin{table}[tb]\centering\small\setlength{\tabcolsep}{4pt}"
    yield (
        r"\caption{Rereading the practice pool at the same proposals. "
        r"Counts cover eligible shared proposals on Original histories. "
        r"Rows with a new draw give expectations over all samples. "
        r"Harm counts admissions that lower the total correct on earlier test items. "
        r"The percentage is the ratio of expected harmful admissions to expected admissions. "
        r"Gain and loss are contributions in percentage points per arrival from these proposals only.}"
    )
    yield r"\label{tab:redraw}\begin{tabular}{llrrrrr}\toprule"
    yield r"Model & Audit & Admit & Harm & Harm (\%) & Gain & Loss\\\midrule"
    for i, (m, model) in enumerate(MODELS.items()):
        if i:
            yield r"\midrule"
        comparisons = data[m]["comparisons"]
        for j, (gate, label) in enumerate(GATES.items()):
            x = comparisons[gate]
            count = ".1f" if gate.startswith("fresh") else ".0f"
            values = [format(x[k], count) for k in ("allowed", "harmful")]
            values.append(f"{x['harm_rate'] * 100:.1f}" if x["harm_rate"] is not None else "n/a")
            values.extend(f"{x[k]:+.2f}" if abs(x[k]) >= .005 else "0.00"
                          for k in ("gain_pp", "loss_pp"))
            yield " & ".join([model if j == 0 else "", label, *["$" + v + "$" for v in values]]) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    values = json.loads((args.repository / "results/replaycheck/redraw.json").read_bytes())
    source = ("\n".join(render(values)) + "\n").encode()
    path = Path(__file__).with_name("redraw-data.tex")
    if args.write:
        path.write_bytes(source)
    if path.read_bytes() != source:
        raise ValueError("Check redraw-data.tex")
    print("Practice redraw table verified")


if __name__ == "__main__":
    main()
