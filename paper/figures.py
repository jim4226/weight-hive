"""Vector figures drawn from the checked, public task-level aggregates."""

from pathlib import Path
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/prospect"
OUT = ROOT / "paper/fig"
IDS = ("qwen", "smol", "large")
LAB = ("Qwen2.5 · 0.5B", "SmolLM2 · 360M", "Qwen2.5 · 1.5B")
INK, MUTED, GRID = "#172735", "#435766", "#dbe2e5"
TEAL, COCOA, INDIGO, GREY = "#00665f", "#a25119", "#515594", "#566777"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "ytick.color": MUTED,
    "xtick.color": MUTED,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 8.1,
    "axes.spines.left": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": False,
    "axes.labelsize": 8.3,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.titlepad": 7,
    "axes.titlecolor": INK,
    "legend.frameon": False,
    "axes.unicode_minus": True,
    "svg.fonttype": "path",
    "svg.hashsalt": "WH-study-2026",
    "savefig.facecolor": "white",
}


def tidy(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, lw=0.56)
    ax.tick_params(length=0, pad=3)
    if direction == "y":
        ax.axhline(0, color="#8595a1", linewidth=0.75, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    else:
        ax.axvline(0, color="#768998", linewidth=0.8, zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


def save(fig, where):
    where.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(where, format="svg", metadata={"Date": None, "Creator": "Weight Hive | Matplotlib"})
    plt.close(fig)
    # Normalise Matplotlib's path separators and line endings on both platforms.
    lines = where.read_text(encoding="utf8").splitlines()
    where.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf8"))


def paths(items, where):
    """Same scale across models. The zero line is the unmodified checkpoint."""
    z = [0, 11, 22, 33, 44]
    fig, axes = plt.subplots(1, 3, figsize=(6.44, 2.32), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.982, bottom=0.20, top=0.715, wspace=0.125)
    styles = [
        ("share", "Always share", COCOA, "s", (0, (4, 2))),
        ("blind", "Self-labels", INDIGO, "^", (0, (1.4, 1.8))),
        ("checked", "Checked model", TEAL, "o", "-"),
    ]
    for ax, name, v in zip(axes, LAB, items):
        tidy(ax)
        ax.set_title(name)
        for method, label, color, mark, ls in styles:
            values = v["new"][method]
            y = [q - values[0] for q in values]
            ax.plot(
                z,
                y,
                lw=1.75 if method == "checked" else 1.25,
                marker=mark,
                markersize=4.2,
                markeredgewidth=0.5,
                markeredgecolor="white",
                linestyle=ls,
                color=color,
                label=label,
            )
        ax.set_xlim(-2, 46)
        ax.set_xticks(z)
        ax.margins(y=0.18)
    axes[0].set_ylabel("Change in accuracy (pp)")
    fig.text(0.54, 0.016, "Tasks encountered", ha="center", va="bottom", color=MUTED)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="upper center",
        ncol=3,
        columnspacing=1.5,
        handletextpad=0.45,
        handlelength=2.2,
        bbox_to_anchor=(0.53, 1.02),
    )
    save(fig, where)


def forest(items, where):
    names = [
        ("checked", "Checked model"),
        ("student", "Trained voter"),
        ("rule_checked", "Rule + check"),
        ("share", "Always share"),
        ("agreement", "Agreement"),
        ("blind", "Self-labels"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.44, 3.42), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.968, top=0.795, bottom=0.164, wspace=0.2)
    colors = (TEAL, COCOA, INDIGO)
    markers = ("o", "s", "^")
    for ax, title, domain in zip(axes, ("New tasks", "Return visits"), ("new", "old")):
        tidy(ax, "x")
        ax.set_title(title)
        for y in (0.5, 1.5, 2.5, 3.5, 4.5):
            ax.axhline(y, color=GRID, linewidth=0.43, zorder=0)
        for j, d in enumerate(items):
            for i, (tag, _) in enumerate(names):
                m = d["contrasts"][f"{domain} {tag} - base"]
                center = m["delta"]
                left, right = m["interval"]
                y = len(names) - 1 - i + (0.205 - j * 0.205)
                ax.plot([left, right], [y, y], lw=1.0, color=colors[j], solid_capstyle="round")
                ax.plot(
                    center,
                    y,
                    marker=markers[j],
                    color=colors[j],
                    ms=4.1,
                    mec="white",
                    mew=0.45,
                    ls="",
                )
        ax.set_yticks(list(range(len(names))), [x[1] for x in reversed(names)])
        ax.set_ylim(-0.5, 5.5)
        ax.margins(x=0.10)
    keys = [Line2D([], [], color=c, marker=m, lw=1, ms=4) for c, m in zip(colors, markers)]
    fig.legend(
        keys,
        LAB,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.014),
        ncol=3,
        handlelength=1.25,
        columnspacing=1.3,
        handletextpad=0.45,
    )
    fig.text(
        0.59, 0.02, "Accuracy change from the starting checkpoint (pp)", ha="center", color=MUTED
    )
    save(fig, where)


def trajectories(items, where):
    fig, axes = plt.subplots(1, 3, figsize=(6.44, 2.65), sharey=True)
    fig.subplots_adjust(left=0.111, right=0.98, top=0.79, bottom=0.235, wspace=0.135)
    for ax, name, v in zip(axes, LAB, items):
        tidy(ax)
        ax.set_title(name)
        start = v["final"]["base"]
        for tag, desc, style in [
            ("fork", "Fork all", (COCOA, "s", "--")),
            ("share", "Share all", (INDIGO, "^", ":")),
            ("checked", "Checked model", (TEAL, "o", "-")),
        ]:
            color, mark, ls = style
            values = [start, *v["return_stages"][tag][:3]]
            ax.plot(
                range(4),
                [q - start for q in values],
                label=desc,
                color=color,
                linestyle=ls,
                marker=mark,
                ms=4,
                lw=1.45,
                mec="white",
                mew=0.4,
            )
        ax.set_xticks(range(4), ["Base", "Before", "After", "Final"])
        ax.tick_params(axis="x", labelsize=7.35)
        ax.margins(x=0.1, y=0.15)
    axes[0].set_ylabel("Accuracy change (pp)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        ncol=3,
        handlelength=1.7,
        columnspacing=1.6,
        handletextpad=0.5,
        bbox_to_anchor=(0.52, 0.008),
    )
    save(fig, where)


def mapping(source, where):
    """Linearly mix the two observed accuracies, without simulating new requests."""
    fig, axes = plt.subplots(1, 3, figsize=(6.44, 1.98), sharey=True)
    fig.subplots_adjust(left=0.107, right=0.975, bottom=0.238, top=0.70, wspace=0.17)
    for ax, name, model in zip(axes, LAB, IDS, strict=True):
        d = json.loads((source / f"{model}.json").read_bytes())["summary"]
        a = d["accuracy"]["one"]
        b = d["accuracy"]["both"]
        x = d["crossover"]
        left, right = a["original"], a["reversed"]
        if (
            abs(b["original"] - b["reversed"]) > 1e-5
            or x is None
            or not (0 < x < 1)
            or abs(left * (1 - x) + right * x - b["original"]) > 1e-4
        ):
            raise ValueError("Expected a cross-over for each model")
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.57, color=GRID)
        ax.set_xlim(-0.045, 1.045)
        ax.set_ylim(39, 75)
        ax.tick_params(length=0, pad=3)
        ax.set_xticks([0, .5, 1], ["0", "50", "100"])
        ax.set_yticks([40,50,60,70])
        ax.set_title(name, pad=4, color=INK)
        ax.plot([0,1],[left,right], marker="o", ms=3.9, color=INDIGO, lw=1.55,
                label="Fit one order")
        ax.plot([0,1],[b["original"],b["reversed"]], marker="s", ms=3.4,
                color=TEAL, lw=1.55, linestyle=(0,(3.6,1.6)), label="Fit both orders")
        ax.scatter([x],[b["original"]],s=23,c=COCOA,edgecolors="white",
                   linewidth=.72, zorder=4, label="Equal estimated accuracy")
        ax.annotate(f"{x:.1%}", (x, b["original"]), xytext=(4.8,5.3),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=8.0, color=COCOA, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    fig.supxlabel("Return requests with the answer letters reversed (%)",
                  fontsize=8.3, x=.54, y=.018, color=MUTED)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3, loc="upper center", handlelength=1.8,
               columnspacing=1.7, handletextpad=0.55, bbox_to_anchor=(.53,1.01))
    save(fig,where)


def comparison(items, results, where):
    """The trajectories and a separate end-state test with its own domain intervals."""
    fig, axes = plt.subplots(
        1, 3, figsize=(6.44, 2.40), sharey=True,
        gridspec_kw={"width_ratios": [1.12, 1.12, 0.86]},
    )
    fig.subplots_adjust(left=.091, right=.987, top=.713, bottom=.225, wspace=.145)
    colors = (TEAL, COCOA, INDIGO)
    marks = ("o", "s", "^")
    styles = ("-", (0, (2, 1.5)), (0, (4, 1.6)))
    for j, ax in enumerate(axes):
        tidy(ax)
        ax.set_title(("Binary tasks", "One word", "Both full replies")[j])
        ax.set_ylim(-5.8, 7.2)
        ax.set_yticks([-4,-2,0,2,4,6])
        if j == 2:
            ax.set_xlim(-.6,1.6)
            for x,i in enumerate((0,2)):
                path = results / "paired" / (IDS[i] + ".json")
                block = json.loads(path.read_bytes())["summary"]["held"]
                est = block["strict_both"]["checked_vs_base"]
                lo,hi = est["interval"]
                y = est["delta"]
                ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt=marks[i],ms=5.3,lw=1.4,
                            capsize=3.6,color=colors[i],zorder=3)
            ax.set_xticks([0,1],["0.5B","1.5B"])
            ax.set_xlabel("Qwen after 12", labelpad=3.2)
            continue
        inc = (11, 3)[j]
        ax.set_xlim(-.21*inc, 4.23*inc)
        steps = [inc*i for i in range(5)]
        ax.set_xticks(steps)
        for i, key in enumerate(IDS):
            if j and key == "smol":
                continue
            series = items[i]["new"]["checked"]
            if j:
                doc = json.loads((results / "fieldtest" / (key + ".json")).read_bytes())
                series = doc["summary"]["checked"]["new"][0]
            ax.plot(steps, [v - series[0] for v in series], marker=marks[i],
                    ms=4.65, color=colors[i],lw=1.55, label=LAB[i],
                    markeredgecolor="white",markeredgewidth=.55,linestyle=styles[i])
        ax.set_xlabel(("Practice tasks", "Practice domains")[j], labelpad=3.2)
    axes[0].set_ylabel("Accuracy change (pp)", fontsize=8.1, labelpad=2.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",handlelength=2.1,
               columnspacing=1.5, handletextpad=.48, bbox_to_anchor=(.53,1.02))
    save(fig, where)


def build(source=DATA, dest=OUT):
    items = [json.loads((source / f"{model}-stats.json").read_bytes()) for model in IDS]
    if [item["model"] for item in items] != list(IDS):
        raise ValueError("Wrong study model order")
    with mpl.rc_context(STYLE):
        paths(items, dest / "transfer.svg")
        comparison(items, source.parent, dest / "comparison.svg")
        forest(items, dest / "contrasts.svg")
        trajectories(items, dest / "stages.svg")
        mapping(source.parent / "swaptest", dest / "mapping.svg")


if __name__ == "__main__":
    build()
