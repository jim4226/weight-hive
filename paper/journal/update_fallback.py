"""Render both outcomes and all planned contrasts for the post-result rerun."""

import argparse
import json
import math
from pathlib import Path

NAMES = {
    "sample_keep": "16, discard",
    "sample_save": "16, save",
    "full_keep": "All, discard",
    "full_save": "All, save",
}
PAIRS = [(1, 0), (2, 0), (3, 2), (3, 1), (3, 0)]


def value(q, sign=False):
    if not math.isfinite(q):
        raise ValueError("Missing quantity")
    return f"${q:+.2f}$" if sign and abs(q) >= .005 else f"${q:.2f}$"


def table(data):
    if set(data["means"]) != set(NAMES) or len(data["final"]) != 5:
        raise ValueError("Expected all four treatments and five effects")
    if (data["seed"], data["draws"]) != (722901, 10000):
        raise ValueError("Bootstrap settings")
    yield r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{3.6pt}"
    yield (r"\caption{Exploratory rerun on Qwen 1.5B. Each policy starts from the same "
           r"checkpoint. The Rows column gives the old audit items needed per arrival, averaged "
           r"over all offers, if only qualifying shares are checked. Shares, saved vetoes "
           r"and total private vectors are means per 30 offers. Gain, loss and untouched "
           r"panel change are in points. Final and reversed accuracies are percentages.}")
    yield r"\label{tab:fallback}\begin{tabular}{lrrrrrrrrr}\toprule"
    yield r"Check, veto & Rows & Shares & Saved & Private & Gain & Loss & Panel & Final & Reversed\\\midrule"
    for key, label in NAMES.items():
        m = data["means"][key]
        if not (0 <= m["redirected"] <= m["forks"] <= 30 - m["shares"] + .000001):
            raise ValueError("Invalid capacity counts")
        if (key.endswith("save") and m["redirected"] != m["vetoes"]) or (
                key.endswith("keep") and m["redirected"] != 0):
            raise ValueError("Veto destination")
        row = [label]
        for col in ("old_rows", "shares", "redirected", "forks", "gain", "loss", "panel", "final", "swap"):
            row.append(value(m[col], col in ("gain", "loss", "panel")))
        yield " & ".join(row) + r" \\"
    yield r"\bottomrule\end{tabular}\par\medskip"
    yield r"\begin{tabular}{llrr}\toprule"
    yield r"Policy & Comparator & Final difference (points) & 95\% order interval\\\midrule"
    for i, j in PAIRS:
        left, right = list(NAMES)[i], list(NAMES)[j]
        est, lo, hi = data["final"][left + "-" + right]
        diff = data["means"][left]["final"] - data["means"][right]["final"]
        if abs(diff-est) > 2.e-6 or not math.isfinite(lo + hi) or lo > hi:
            raise ValueError("Inconsistent effect")
        yield " & ".join([NAMES[left], NAMES[right], value(est, True),
                          f"$[{lo:+.2f}, {hi:+.2f}]$"]) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads((args.repository/"results/replaycheck/fallback.json").read_bytes())
    target = args.repository / "paper/journal/fallback-data.tex"
    payload = ("\n".join(table(data)) + "\n").encode()
    if args.write:
        target.write_bytes(payload)
    if target.read_bytes() != payload:
        raise ValueError("Unexpected exploratory results table")
    print("Exploratory table matches four histories per schedule and all five effects")


if __name__ == "__main__":
    main()
