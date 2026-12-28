"""Rebuild the secondary reference tables and capacity plot."""

import argparse
import gzip
import json
import math
from pathlib import Path

LABELS = {"large": "Qwen 1.5B", "qwen": "Qwen 0.5B", "smol": "SmolLM2 360M"}
PALETTE = (("fitted", "hiveink,very thick"), ("reversed", "hivebrown,thick,dashed"))


def signed(x):
    return f"{x:+.2f}" if abs(x) >= 0.005 else "0.00"


def vote_readback(root):
    # The arithmetic rule and the language-model voter may break ties differently.
    fractions = []
    for m in LABELS:
        inp = root/(m+"-decisions.json.gz")
        decisions = json.loads(gzip.decompress(inp.read_bytes()))
        gaps = []
        for run in decisions:
            for row in run["rows"][0]:
                choice, _, base, fitted, before, shared = row[:6]
                counts = (before+base, shared+fitted, before+fitted)
                gaps.append(max(counts) - counts[choice])
        if len(gaps) != 296*30 or min(gaps) < 0:
            raise ValueError("Menu totals changed")
        fractions.append(f"{100*gaps.count(0)/len(gaps):.1f}"+r"\%")
    return (
        r"\paragraph{Reading the menu.} On Original histories the model voted for a "
        r"highest-scoring action on " + fractions[0]+", "+fractions[1]+" and "+fractions[2]
        + r" of offers for Qwen 1.5B, Qwen 0.5B and SmolLM2, respectively. "
        r"This includes ties and uses the probe scores before the veto. Choosing the "
        r"highest count perfectly would still leave the question of whether those "
        r"scores predict the effects on other examples."
    )


def tables(data, ci):
    yield r"\begin{table}[ht]\centering\small"
    yield (r"\caption{Secondary reference policies. Final accuracy on the 30 encountered tasks, "
           r"accuracy after reversing the letters, change on the untouched panel (points) "
           r"and private vectors per history. Count uses arithmetic to choose the largest "
           r"probe score. Its two versions apply different replay checks to that choice.}")
    yield r"\label{tab:reference}\setlength{\tabcolsep}{5pt}"
    yield r"\begin{tabular}{llrrrr}\toprule"
    yield r"Model & Policy & Fitted (\%) & Reversed (\%) & Panel & Vectors \\\midrule"
    labels = dict(frozen="Frozen", share="Always share", private="Always fork",
                  count_original="Count, Original", count_exposed="Count, Exposed")
    for a, (m, model) in enumerate(LABELS.items()):
        if a:
            yield r"\midrule"
        for b, (key, name) in enumerate(labels.items()):
            z = data[m][key]
            yield " & ".join((model if b == 0 else "", name, f"{z['fitted']:.2f}",
                              f"{z['reversed']:.2f}", signed(z['panel_change']),
                              f"{z['mean_specialists']:.2f}")) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"
    yield r"\begin{table}[ht]\centering\small"
    yield (r"\caption{Which eight specialists to keep? Final accuracy and the advantage "
           r"of ranking over uniform retention at the same capacity. The uniform result is "
           r"the exact expectation. Intervals capture order sensitivity only. The chosen bank "
           r"is fixed before either evaluation.}")
    yield r"\label{tab:capacity}\setlength{\tabcolsep}{4pt}"
    yield r"\begin{tabular}{llrrr}\toprule"
    yield (r"Model & Mapping & Ranked (\%) & Uniform (\%) & "
           r"Difference in points [95\%] \\\midrule")
    for m, model in LABELS.items():
        for j, (field, _) in enumerate(PALETTE):
            rec = data[m]["curve_"+field][8]
            mid, lo, hi = ci[m][field]
            if rec["k"] != 8 or abs(rec["difference"] - mid) > 1.1e-6:
                raise ValueError("Incorrect capacity contrast")
            yield " & ".join((model if not j else "", field.title(),
                              f"{rec['ranked']:.2f}", f"{rec['uniform']:.2f}",
                              "$"+signed(mid)+r"~["+signed(lo)+", "+signed(hi)+"]$")) + r" \\"
    yield r"\bottomrule\end{tabular}\end{table}"


def plot(data):
    magnitude = max(abs(item["difference"]) for m in LABELS for field, _ in PALETTE
                    for item in data[m]["curve_"+field])
    top = max(1, math.ceil(magnitude))
    yield r"\begin{figure}[ht]\centering"
    yield r"\definecolor{hiveink}{RGB}{12,80,111}\definecolor{hivebrown}{RGB}{152,69,28}"
    yield r"\begin{tikzpicture}[x=1pt,y=1pt,font=\footnotesize\sffamily]"
    yield r"\draw[hiveink,very thick] (70,120)--(91,120);"
    yield r"\node[anchor=west] at (94,120) {Fitted mapping};"
    yield r"\draw[hivebrown,thick,dashed] (216,120)--(237,120);"
    yield r"\node[anchor=west] at (240,120) {Reversed mapping};"
    for k, (m, model) in enumerate(LABELS.items()):
        start = 16+k*136
        yield r"\begin{scope}[xshift="+str(start)+"pt]"
        yield r"\node[font=\small\sffamily\bfseries] at (54,99) {"+model+"};"
        for s in (-1, 0, 1):
            h = 45 + 37*s
            color = "black!50" if not s else "black!17"
            yield rf"\draw[{color}] (0,{h})--(108,{h});"
            yield rf"\node[anchor=east] at (-1,{h}) " + "{$"+str(s*top)+"$};"
        yield r"\draw[black!38,densely dotted] (28.8,8)--(28.8,82);"
        for cap in (0, 8, 16, 24, 30):
            yield rf"\node at ({cap*3.6:.1f},-3) {{{cap}}};"
        for field, style in PALETTE:
            coords = " ".join(f"({r['k']*3.6:.1f},{45+r['difference']*37/top:.4f})"
                              for r in data[m]["curve_"+field])
            yield r"\draw["+style+",line join=round] plot coordinates {"+coords+"};"
        yield r"\end{scope}"
    yield r"\node at (206,-18) {Specialists retained out of 30};"
    yield r"\end{tikzpicture}"
    yield (r"\caption{Return advantage of ranked retention over uniform retention in percentage "
           r"points. Each pair of curves uses the same bank. The dotted line marks the "
           r"eight-vector comparison. At both endpoints the methods agree by construction.}")
    yield r"\label{fig:capacity}\end{figure}"


def create(folder, write=False):
    root = folder/"results"/"replaycheck"
    data, ci = [json.loads((root/(name+".json")).read_bytes())
                for name in ("references", "reference-intervals")]
    if not ci["capacity"] == data["capacity"] == 8:
        raise ValueError("Incorrect target budget")
    lines = [vote_readback(root), *tables(data["models"], ci["models"]), *plot(data["models"])]
    payload = ("\n".join(lines)+"\n").encode()
    dest = Path(__file__).parent/"reference-data.tex"
    if write:
        dest.write_bytes(payload)
    if dest.read_bytes() != payload:
        raise ValueError("Changed reference tables or chart")
    print("Verified reference comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    create(args.folder, args.write)
