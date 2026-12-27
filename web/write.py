"""Build the offline placement calculator using only published aggregates."""

import argparse
from html import escape
import json
from pathlib import Path
import re

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DEST = ROOT / "docs" / "when-to-write.html"


def read(name):
    return json.loads((ROOT / "results" / name).with_suffix(".json").read_bytes())


def row(name, *values, flag=False):
    cells = "".join("<td>" + escape(str(x)) + "</td>" for x in values)
    return (
        ('<tr class="marked">' if flag else "<tr>")
        + '<th scope="row">'
        + escape(name)
        + "</th>"
        + cells
        + "</tr>"
    )


def placements():
    stats = read("reader/placement")
    plans = read("reader/placement_lock")["validation"]
    sources = {}
    rows, notes = [], []
    for key, label in (("readers", "Readers"), ("banking", "Banking")):
        d = stats[key]
        primary = d["programs"]
        a, b = (d["intervals"][n] for n in ("matching", "unrelated"))
        sources[key] = dict(
            rows=d["rows"],
            base=d["initial"] / d["rows"],
            match=a["gain"],
            other=b["gain"],
            ownCI=[a["low"], a["high"]],
            otherCI=[b["low"], b["high"]],
        )
        for name, rate in (("call", 0.375 * a["gain"]), ("write", 0.5 * (a["gain"] + b["gain"]))):
            actual = primary[name]["accuracy"] - sources[key]["base"]
            if abs(actual - rate) > 1e-12:
                raise ValueError("Assignment weights changed")
        decision = plans[key]["actions"]["single"]
        if primary[decision] != primary["single"]:
            raise ValueError("Wrong validation decision")
        rows.append(
            row(
                label,
                f"{decision.title()} · {primary['single']['accuracy']:.2%}",
                f"{primary['choose']['accuracy']:.2%}",
            )
        )
        pair = d["intervals"]["choose_minus_single"]
        notes.append(f"{label} {100 * pair['low']:+.2f} to {100 * pair['high']:+.2f}")
    notes = "Paired 95% intervals for choosing per edit, in points. " + ". ".join(notes) + "."
    return sources, dict(
        PATCHES=str(sum(stats[k]["groups"] for k in sources)),
        PICKS="".join(rows),
        UNCERTAINTY=notes.replace("-", "−"),
    )


def personal():
    d = read("reader/summary")
    plans = read("reader/lock")["history"]["prefixes"]
    hist = d["history"]
    n = d["rows"]
    if n != hist["rows"]:
        raise ValueError("Mismatched history")
    keys = ("4", "16", "64", "256", "full")
    labels = dict(
        blind="No reader ID",
        table="Offsets only",
        enabled="Enabled specialists",
        all="All specialists",
    )
    case, caprows = {}, []
    for key in keys:
        meta = plans[key]
        h = hist["prefixes"][key]
        rates = {
            namer: rec["correct"] / n
            for namer, rec in dict(blind=hist["blind"], **h["methods"]).items()
        }
        interval = h["comparisons"]["enabled_minus_table"]
        case[key] = dict(
            count=meta["feedback_rows"],
            enabled=meta["enabled_readers"],
            rates=rates,
            **{p: interval[p] for p in ("fixed", "broken", "low", "high")},
        )
        caprows.append(
            row(
                "All" if key == "full" else key,
                *(f"{rates[k]:.2%}" for k in ("table", "enabled", "all")),
                flag=key == "full",
            )
        )
    bars = ""
    for key, name in labels.items():
        value = case["full"]["rates"][key]
        bars += f'<div class="item"><span>{name}</span><b id="{key}Rate">{value:.2%}</b><i id="{key}Fill" style="width:{value:.3%}"></i></div>'
    return dict(people=d["readers"], history=case), dict(BARS=bars, CAPS="".join(caprows))


def runtime():
    d = read("reader/speed")
    costs = d["median_ns_per_row"]
    calls = d["calls"]
    names = dict(
        table="Offsets only", enabled="All enabled", cascade="Two checks", runner="Top three"
    )
    rows = [
        row(label, f"{calls[key]:,}", f"{costs[key]:.1f}", flag=key == "runner")
        for key, label in names.items()
    ]
    saved = 1 - calls["runner"] / calls["enabled"]
    time = 1 - costs["runner"] / costs["enabled"]
    summary = (
        f"We cut full specialist calls from {calls['enabled']:,} to {calls['runner']:,}. "
        f"A check using the three leading labels skipped {saved:.1%} of calls. "
        f"All {d['rows']:,} final answers stayed the same, errors included."
    )
    note = (
        f"The decision took {time:.1%} less time than running every enabled specialist. "
        "The timer includes the partial matrix reads used to check each choice. "
        "We developed this shortcut after seeing the first results and retested on the same judgments."
    )
    return dict(SPEED="".join(rows), SAVINGS=summary, COSTNOTE=note)


def interference():
    r = read("speech/refinement")
    n = r["rows"]
    k = r["correct"]
    c = read("speech/curvature")
    m = c["policies"]["wide_all"]
    p = read("speech/prose")
    wide = f"On {n:,} banking requests, updating shared weights improved accuracy from {k['initial'] / n:.2%} to {k['write'] / n:.2%}. Letting the update use all 4,864 inputs to the last projection reached {k['wide_all'] / n:.2%} in a follow-up on those same requests."
    refit = f"The top exploratory variant got {k['wide_late']:,} right ({k['wide_late'] / n:.2%}). A conventional classifier trained afresh got {k['pool_xz']:,} right ({k['pool_xz'] / n:.2%}). One answer separates them."
    policies = p["methods"]
    drift = "".join(
        row(name, m[key]["top_changes"], policies[key]["top_changes"], flag=key == "weighted")
        for key, name in (
            ("free", "Ordinary"),
            ("protected", "Protect old heads"),
            ("weighted", "Also limit drift"),
        )
    )
    note = f"One wider banking edit changed {m['free']['old']['pooled']['changed']} answers from an older classifier. We could preserve its answers, but that still left the language model free to change. A second constraint steered changes away from directions where output probabilities were particularly sensitive."
    outside = f"Assistant covers {c['prompts']:,} prompts. Prose covers {p['rows']} WikiText passages. An unchanged first choice can still hide probability shifts. Lower drift measures similarity to the original, not better writing."
    return dict(WIDE=wide, REFIT=refit, DRIFT=drift, OUTSIDE=note, PROSE=outside)


def guard():
    d = read("guard/summary")
    lang, bank = d["language"], d["banking"]
    old = lang["methods"]["earlier"]
    both = lang["methods"]["combined"]
    if not d["outcomes"]["combined"]["passed"] or d["outcomes"]["both"]["passed"]:
        raise ValueError("Guard outcomes changed")
    table = "".join(
        row(
            title,
            f"{bank['methods'][k]['correct'] / bank['rows']:.2%}",
            f"{lang['methods'][k]['top_changes']:,}",
            f"{d['reader']['methods'][k]['enabled']['changed']:,}",
            flag=k == "combined",
        )
        for k, title in [
            ("earlier", "Share"),
            ("both", "Constrain and share"),
            ("call", "Call"),
            ("combined", "Constrain and call"),
            ("ideal", "Known service"),
        ]
    )
    intro = (
        f"The earlier banking edit changed {old['top_changes']} top predictions on "
        f"{lang['rows']:,} fresh passages. We tried limiting the edit and teaching the model "
        f"when to call it. Together they brought that count to {both['top_changes']}."
    )
    note = (
        f"Average shift in the full token distribution fell by "
        f"{1 - both['mean_kl'] / old['mean_kl']:.1%} under forward KL. "
        f"The model still called the banking tool for {both['calls']} passages. "
        "When the destination is known, use the service key."
    )
    return dict(GUARD=table, MEASURE=intro, SWITCH=note)


def render():
    sources, choices = placements()
    people, counts = personal()

    def load(name):
        return (WEB / name).read_text(encoding="utf8")

    retrained = read("refit_reader/summary")["methods"]
    values = dict(
        DATA=json.dumps(
            dict(sources=sources, **people), separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c"),
        CSS=load("decision.css") + "\n" + load("write.css"),
        JS=load("write.js"),
        SECOND=", ".join(
            f"{retrained[key]['accuracy']:.2%} {label}"
            for key, label in (
                ("table", "with offsets"),
                ("enabled", "with selected tools"),
                ("all", "with all 67"),
            )
        ),
        **choices,
        **counts,
        **runtime(),
        **interference(),
        **guard(),
    )
    page = load("write.html")
    for key, data in values.items():
        token = "@@" + key + "@@"
        if page.count(token) != 1:
            raise ValueError(f"Wrong number of {key} tokens")
        page = page.replace(token, data)
    if re.search(r"@@\w+@@", page):
        raise ValueError("A field was left unfilled")
    return page.encode("utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cmd = cli.parse_args()
    output = render()
    if cmd.check:
        if DEST.read_bytes() != output:
            raise SystemExit("Rebuild with python -I -S web/write.py")
    else:
        DEST.write_bytes(output)
    print(DEST.name, len(output), "bytes")
