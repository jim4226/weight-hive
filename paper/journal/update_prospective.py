"""Make the paired interval plot and prospective tables from released estimates."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {"large": "Qwen 1.5B", "qwen": "Qwen 0.5B", "smol": "SmolLM2 360M"}
ARMS = ["original", "exposed", "random"]


def signed(x):
    return f"{x:+.2f}" if abs(x) >= 0.005 else "0.00"


def mathrow(header, values):
    return " & ".join(header + ["$" + v + "$" for v in values]) + r" \\"


def table(data):
    yield r"\begin{table}[tb]"
    yield (
        r"\caption{Three policies on the same schedules. Before and Final are accuracies "
        r"in percent. Gain is immediate improvement and Loss is subsequent forgetting, "
        r"both in percentage points. Panel is the change on seven untouched tasks in points. "
        r"Shares and forks are means per 30 offers. Each arm accumulates its own history.}"
    )
    yield r"\label{tab:prospective}\centering\small\setlength{\tabcolsep}{5pt}"
    yield r"\begin{tabular}{llrrrrrrr}\toprule"
    yield r"Model & Gate & Before & Gain & Loss & Final & Panel & Shares & Forks\\\midrule"
    for k, (m, name) in enumerate(MODELS.items()):
        if k:
            yield r"\midrule"
        for i, arm in enumerate(ARMS):
            z = data[m]["arms"][arm]
            values = [
                f"{z['before']:.2f}",
                signed(z["gain"]),
                signed(z["loss"]),
                f"{z['final']:.2f}",
                signed(z["unseen_net"]),
                f"{z['shares'] / data[m]['histories']:.2f}",
                f"{z['mean_forks']:.2f}",
            ]
            yield mathrow([name if not i else "", arm.title()], values)
    yield r"\bottomrule\end{tabular}\end{table}"


def plot(data):
    yield r"\begin{figure}[tb]\centering"
    yield r"\definecolor{hiveblue}{RGB}{13,75,109}\definecolor{hivegray}{RGB}{65,71,78}"
    yield r"\begin{tikzpicture}[font=\footnotesize\sffamily,x=1pt,y=1pt]"
    yield r"\node[anchor=west,font=\footnotesize\sffamily\bfseries] at (0,121) {Exposed vs.};"
    yield r"\node[font=\footnotesize\sffamily\bfseries] at (183,121) {Loss prevented (pp)};"
    yield r"\node[font=\footnotesize\sffamily\bfseries] at (337,121) {Immediate gain difference (pp)};"
    records = []
    for m, name in MODELS.items():
        for base in ("original", "random"):
            p = data[m]["paired"]["exposed-" + base]
            records.append((name, base, p["protection"]["paired"], p["gain"]["paired"]))
    # Both axes span 1.5 percentage points. Center the second on the
    # midpoint of its non-inferiority margin and zero. Never clip an interval.
    origins = {183: 0, 337: -0.50}

    def axis(center, value):
        offset = value - origins[center]
        if not -.75 <= offset <= .75:
            raise ValueError("Contrast outside figure. Revisit limits before rendering.")
        return center + 84 * offset

    for center, margin in [(183, 0), (337, -1)]:
        for j in range(-3, 4):
            z = origins[center] + j / 4
            x = axis(center, z)
            yield rf"\draw[black!16,line width=.4pt] ({x:.2f},7) -- ({x:.2f},112);"
            label = "$" + f"{z:g}" + "$"
            yield rf"\node at ({x:.2f},-1) {{{label}}};"
        gate = axis(center, margin)
        yield rf"\draw[black!72,densely dashed,line width=.7pt] ({gate:.2f},7) -- ({gate:.2f},112);"
    for i, (name, base, protect, benefit) in enumerate(records):
        y = 104 - (i // 2) * 37 - (i % 2) * 14
        color = "hiveblue" if base == "original" else "hivegray"
        if not i % 2:
            yield rf"\node[anchor=west] at (0,{y - 7}) {{{name}}};"
        yield rf"\node[anchor=east,{color}] at (111,{y}) {{{base.title()}}};"
        for c, (value, lo, hi) in [(183, protect), (337, benefit)]:
            x, a, b = [axis(c, z) for z in (value, lo, hi)]
            yield rf"\draw[{color},line width=1.3pt] ({a:.3f},{y}) -- ({b:.3f},{y});"
            if base == "original":
                yield rf"\fill[{color}] ({x:.3f},{y}) circle (2.6pt);"
            else:
                yield rf"\fill[{color}] ({x - 2.3:.3f},{y - 2.3}) rectangle ({x + 2.3:.3f},{y + 2.3});"
    yield r"\end{tikzpicture}"
    yield (
        r"\caption{Paired contrasts for each model. Circles compare Exposed with Original. "
        r"Squares compare Exposed with Random. Lines show 95\% intervals over task orders, "
        r"conditional on the chosen families. To meet the joint criterion, the intervals must "
        r"lie entirely to the right of the dashed lines in both columns. The thresholds are "
        r"0 and $-1$ percentage point, respectively.}"
    )
    yield r"\label{fig:effects}\end{figure}"


def detail(data):
    yield r"\begin{table}[tb]"
    yield (
        r"\caption{One-step comparisons at identical Original states. All gates see the "
        r"same proposals. \emph{Omit} skips protected keys only. \emph{Spread} covers different "
        r"keys without removing protected ones. \emph{Matched} gives the exact expectation for "
        r"selecting as many eligible shares as Exposed uniformly within each history. "
        r"Gain and loss are contributions in points per encountered task. Shares are totals.}"
    )
    yield r"\label{tab:fixed}\centering\small\setlength{\tabcolsep}{4pt}"
    yield r"\begin{tabular}{llrrrrrr}\toprule"
    yield r"Model & Quantity & Original & Omit & Spread & Exposed & Matched & Random\\\midrule"
    for ix, (m, name) in enumerate(MODELS.items()):
        fixed = data[m]["fixed"]
        if ix:
            yield r"\midrule"
        for k, (what, label) in enumerate(
            [("shares", "Shares"), ("gain", "Gain"), ("earlier_loss", "Loss")]
        ):
            cols = []
            for arm in [
                "original",
                "omit_only",
                "spread_only",
                "exposed",
                "count_matched",
                "random",
            ]:
                value = fixed[arm][what]
                cols.append(str(round(value)) if not k else signed(value))
            yield mathrow([name if not k else "", label], cols)
    yield r"\bottomrule\end{tabular}\end{table}"


def extras(data):
    yield from detail(data)
    yield ""
    yield r"\begin{table}[tb]\centering\small\setlength{\tabcolsep}{4.5pt}"
    yield (
        r"\caption{Costs and transfer for each evolving trajectory. Pass is the percentage of "
        r"eligible share proposals accepted. Memory is average extra storage in KiB for "
        r"private vectors. Panel columns give accuracy on untouched keys. Return columns "
        r"compare final with frozen accuracy after reversing the option order only at return.}"
    )
    yield r"\label{tab:costs}\begin{tabular}{llrrrrrrrr}\toprule"
    yield (
        r"& & & & \multicolumn{4}{c}{Panel after offers} & \multicolumn{2}{c}{Reversed}\\"
        r"\cmidrule(lr){5-8}\cmidrule(lr){9-10}"
    )
    yield r"Model & Gate & Pass & KiB & 0 & 10 & 20 & 30 & Frozen & Final\\\midrule"
    for im, (m, name) in enumerate(MODELS.items()):
        if im:
            yield r"\midrule"
        for ix, a in enumerate(ARMS):
            r = data[m]["arms"][a]
            yield mathrow(
                [name if not ix else "", a.title()],
                [f"{100 * r['conditional_pass']:.1f}", f"{r['mean_extra_kib']:.1f}"]
                + [f"{v:.2f}" for v in [*r["panel"], r["swap_base"], r["swap"]]],
            )
    yield r"\bottomrule\end{tabular}\end{table}"
    yield ""
    yield r"\begin{table}[tb]\centering\small\setlength{\tabcolsep}{5pt}"
    yield (
        r"\caption{Exposed compared with Original. Positive values favor Exposed. "
        r"Two columns score each mapping separately. Omit 3 excludes targets sharing "
        r"known source lineages with the earlier study. Signs count the 37 family means "
        r"above, at and below zero. All except signs are percentage points.}"
    )
    yield r"\label{tab:sensitivity}\begin{tabular}{llrrrrr}\toprule"
    yield r"Model & Outcome & First & Reversed & Omit 3 & Median & Signs $(+/0/-)$ \\\midrule"
    for im, (m, name) in enumerate(MODELS.items()):
        if im:
            yield r"\midrule"
        for ix, (f, label) in enumerate(
            [
                ("protection", "Loss prevented"),
                ("gain", "Gain difference"),
                ("final", "Final difference"),
            ]
        ):
            p = data[m]["paired"]["exposed-original"][f]
            fields = [*p["mappings"], p["omit_three"], p["family_median"]]
            yield mathrow(
                [name if not ix else "", label],
                [signed(v) for v in fields] + ["/".join(map(str, p["family_signs"]))],
            )
    yield r"\bottomrule\end{tabular}\end{table}"


def generate(repository, write=False):
    source = repository / "results/replaycheck/summary.json"
    data = json.loads(source.read_bytes())["models"]
    for name, func in (
        ("prospective-data", table),
        ("effects", plot),
        ("prospective-checks", extras),
    ):
        b = ("\n".join(func(data)).rstrip() + "\n").encode()
        path = HERE / (name + ".tex")
        if write:
            path.write_bytes(b)
        if path.read_bytes() != b:
            raise ValueError("Regenerate: " + name)
        print("Verified", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repository", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    generate(a.repository, a.write)
