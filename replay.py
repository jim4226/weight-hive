"""Rebuild the headline scores and trace one specialist from the public tables.

Run with Python 3.11 and no packages. This reads the scored decisions, never the
raw user requests. The separately documented live session loads the real model.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def read(folder, file="summary.json"):
    return json.loads((DATA / folder / file).read_bytes())


def load_rows(folder, file):
    with (DATA / folder / file).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def trace(archive, slot, every=False):
    tools = load_rows("oncall", "tools.csv")
    if not 0 <= slot < len(tools):
        raise ValueError(f"Choose a one-based tool number between 1 and {len(tools)}")
    tool = tools[slot]
    if int(tool["slot"]) != slot:
        raise ValueError("Unexpected tool ordering")
    label = archive["labels"]
    pair = {int(tool["first"]), int(tool["second"])}
    name = " / ".join(label[k] for k in sorted(pair))
    events = [f"Tool {slot + 1}   {name}"]
    visits = calls = fixed = broken = 0
    for n, p in enumerate(load_rows("oncall", "predictions.csv"), 1):
        first, other, near, answer = map(int, (p["caller"], p["runner"], p["memory"], p["target"]))
        if {first, other} != pair:
            continue
        visits += 1
        if visits == 3 and n != int(tool["born"]):
            raise ValueError("Unexpected creation time")
        if int(p["slot"]) != (slot if visits > 3 else -1):
            raise ValueError("Bad specialist availability")
        before = label[first]
        if visits <= 3:
            action = f"kept {before}"
            if visits == 3:
                action += f", then created a tool. Changed coefficients {tool['edits']}/8"
        elif near != other:
            if not every:
                continue
            action = f"kept {before} without a second pass"
        else:
            calls += 1
            after = int(p["writer"])
            if after not in pair:
                raise ValueError("Specialist chose outside its pair")
            fixed += int(after == answer and first != answer)
            broken += int(after != answer and first == answer)
            outcome = (
                "unchanged"
                if first == after
                else "fixed"
                if after == answer
                else "spoiled"
                if first == answer
                else "still wrong"
            )
            action = f"{before} -> {label[after]} ({outcome}, target {label[answer]})"
        events.append(f"  {n:4}   {action}")
    if visits != 3 + int(tool["uses"]):
        raise ValueError("Unexpected return count")
    events.append(
        f"  Returns {visits - 3}   |   Extra calls {calls}   |   Fixes {fixed}   |   Losses {broken}"
    )
    return events


def scores():
    d = read("direct")["accuracy"]
    fresh = read("routing")
    c = read("coverage")["summary"]["384"]["accuracy"]
    m = read("replication")["summary"]["scores"]
    b = read("oncall")
    print("WEIGHT HIVE    /    recorded outcomes")
    print(
        "Direct editing     {:6.2%} unedited   {:6.2%} self-edited   {:6.2%} random".format(
            d["base"], d["writer"], d["random"]
        )
    )
    print(
        "Forced calls       {:6.2%} caller     {:6.2%} after specialist".format(
            fresh["accuracy"]["caller"], fresh["accuracy"]["routed_writer"]
        )
    )
    print(
        "Recurring choices  {:6.2%} caller     {:6.2%} conditional   {:6.2%} switch".format(
            *(b["methods"][k]["accuracy"] for k in ("caller", "writer_checked", "switch"))
        )
    )
    print(
        "CLINC by request   {:6.2%} frozen     {:6.2%} confirmed".format(
            c["frozen"], c["confirmed"]
        )
    )
    print(
        "MASSIVE by label   {:6.2%} frozen     {:6.2%} confirmed".format(
            m["frozen"]["macro"], m["confirmed"]["macro"]
        )
    )
    routing = read("choice")
    print(
        "Model picks tool   {:6.2%} caller     {:6.2%} agreement     {:6.2%} unedited".format(
            *(
                routing["methods"][k]["correct"] / routing["cases"]
                for k in ("caller", "agree", "unedited")
            )
        )
    )
    correction = read("rejection")["test"]
    print(
        "All 76 labels      {:6.2%} frozen     {:6.2%} rejections    {:6.2%} refit once".format(
            *(correction[k]["correct"] / 2048 for k in ("frozen", "reject", "ridge"))
        )
    )
    reserve = read("reserve")
    print(
        "Fresh 76-way test  {:6.2%} ridge      {:6.2%} quarter       {:6.2%} full".format(
            *(
                reserve["test"][k]["correct"] / reserve["cases"]
                for k in ("frozen", "quarter", "full")
            )
        )
    )
    reserve = read("forwarding")
    speech = read("speech")
    rotation = read("speech", "rotation.json")
    print(
        f"Selective calls    {reserve['calls']['call']:,}/{reserve['rows']:,} on new requests"
        f"    {reserve['comparisons']['selective_minus_always']['disagree']} differing decisions"
    )
    print(
        f"Choose an edit     {speech['correct']['self'] / speech['rows']:.2%} original"
        f"    {rotation['correct']['centered'] / speech['rows']:.2%} adjusted"
        f"    {speech['correct']['write'] / speech['rows']:.2%} all shared"
    )
    reader = read("reader")
    m = reader["methods"]
    print(
        f"Reader judgments   {m['blind']['correct']/reader['rows']:.2%} shared"
        f"    {m['table']['correct']/reader['rows']:.2%} plus offsets"
        f"    {m['enabled']['correct']/reader['rows']:.2%} plus enabled specialists"
    )
    extra = read("refit_reader")
    print(
        f"Reused judgments   {extra['methods']['table']['accuracy']:.2%} refit with offsets"
        f"    {extra['methods']['enabled']['accuracy']:.2%} plus enabled specialists"
    )
    guard = read("guard")["language"]
    g = guard["methods"]
    print(
        f"New text           {g['earlier']['top_changes']} top changes after sharing"
        f"    {g['combined']['top_changes']} for the guarded call on {guard['rows']:,} passages"
    )
    interrupted = read("articles")
    words = interrupted["methods"]
    print(
        f"Reading, nats      {words['shared']['nats']:.4f} shared"
        f"    {words['local']['nats']:.4f} specialist"
        f"    {words['tuned_mixed']['nats']:.4f} adaptive memory + edit"
        f"    {words['retain']['nats']:.4f} full text (lower is better)"
    )
    blind = read("blind")
    line = blind["methods"]
    print(
        f"Anonymous, nats    {line['write']['overall']['nats']:.4f} shared"
        f"    {line['chosen']['overall']['nats']:.4f} blind call"
        f"    {line['text_gate']['overall']['nats']:.4f} text preview"
        f"    ({blind['requests']} anonymous requests)"
    )
    manual = read("shelf")["summary"]
    board = manual["methods"]
    print(
        f"Manuals          {board['shared']['all']['correct']:,} shared"
        f"    {board['tools']['all']['correct']:,} calls only"
        f"    {board['text_preview']['all']['correct']:,} text preview"
        f"    ({manual['targets']:,} targets)"
    )
    equal = read("dose")["summary"]["all"]
    gain = equal["contrasts"]["call_over_write"]
    print(
        f"Matched norms    {gain['nats']:+.5f} nats saved by calling vs writing"
        f"    {gain['net']:+} net correct    ({equal['targets']:,} targets)"
    )
    recent = read("single")["summary"]
    for mode, period in (("every", 1), ("quarter", 4)):
        table = recent[mode]["tables"]["half"]
        combo = table["guard_dense"]
        print(
            f"New comments 1/{period}   {table['static']['accuracy']:.2%} fixed blend"
            f"    {table['guard']['accuracy']:.2%} simple controller"
            f"    {combo['accuracy']:.2%} learned controller"
            f"    {1 - combo['call_rate']:.2%} calls skipped (half correct assignments)"
        )
    adaptive = read("carry")["summary"]
    for label, study in (("Readers", adaptive["additional"]["every"]), ("Banking", adaptive["bank"])):
        active, gated = (study["methods"][m] for m in ("live", "gate"))
        print(
            f"{label:8s} reuse    {active['accuracy']:.3%} live    {gated['accuracy']:.3%} selective"
            f"    {1 - gated['calls'] / active['calls']:.2%} fewer calls ({study['n']:,} requests)"
        )
    single_call = read("relay")["summary"]["additional"]["every"]["tables"]["half"]
    print(
        f"Call budget      {single_call['once']['accuracy']:.2%} one call per session"
        f"    {single_call['disagree']['accuracy']:.2%} ask on disagreement"
        f"    {single_call['live']['accuracy']:.2%} live controller (half correct assignments)"
    )
    earlier = read("metastep")["summary"]["every"]["metrics"]
    print(
        f"Earlier replay   {earlier['fresh_dense']['half']['accuracy']:.2%} learn locally"
        f"    {earlier['guard_dense']['half']['accuracy']:.2%} learn and call (half correct assignments)"
    )
    rolling = read("pulse")["summary"]["full"]["all"]["results"]
    print(
        f"Four streams     {rolling['base']['correct']:,} unchanged"
        f"    {rolling['write']['correct']:,} shared"
        f"    {rolling['call']['correct']:,} specialist (48,384 token predictions)"
    )
    trust = read("veto")["summary"]["all"]
    candidates = trust["methods"]
    print(
        f"Evidence         {candidates['preview']['correct']:,} choose once"
        f"    {candidates['revisit']['correct']:,} reconsider"
        f"    {candidates['all']['correct']:,} full mix    ({trust['targets']:,} targets)"
    )
    for corpus, study in read("capacity").items():
        head, packed = (study["scores"][k]["macro"] for k in ("head", "packed"))
        print(
            f"Equal storage      {head:6.2%} head       {packed:6.2%} four packed examples per label ({corpus})"
        )
    print("Compare within a row. The studies use different samples or tasks.")
    return b


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=int, default=1, help="One-based index, as in the HTML report")
    cli.add_argument(
        "--every", action="store_true", help="Include returns that did not trigger a call"
    )
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Check the recorded scores and rebuild the report in memory before the trace",
    )
    args = cli.parse_args()
    if args.verify:
        for name in (
            "scores",
            "direct",
            "routing",
            "oncall",
            "replication",
            "capacity",
            "choice",
            "rejection",
            "ridge",
            "reserve",
            "transfercase",
            "scope",
            "forwarding",
            "speech",
            "vote",
            "enumeration",
            "retention",
            "refinement",
            "curvature",
            "prose",
            "reader",
            "reader_refit",
            "placement",
            "timing",
            "speed",
            "context",
            "articles",
            "blind",
            "blind_timing",
            "reuse",
            "service",
            "dose",
            "veto",
            "streaming",
            "handoff",
            "metastep",
            "pulse",
            "single",
            "relay",
            "carry",
            "dispatch",
            "interval",
            "prospect",
            "beyond",
            "probation",
            "gateluck",
            "swaptest",
            "keyless",
            "layoutcheck",
            "fieldtest",
            "paired",
        ):
            subprocess.run(
                [sys.executable, "-I", "-S", f"tools/audit_{name}.py"], cwd=ROOT, check=True
            )
        subprocess.run(
            [sys.executable, "-I", "-S", "web/build.py", "--check"], cwd=ROOT, check=True
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "web/decision.py", "--check"], cwd=ROOT, check=True
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "web/placement.py", "--check"], cwd=ROOT, check=True
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "web/write.py", "--check"], cwd=ROOT, check=True
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "tools/verify_preprint.py", "--record-only"], cwd=ROOT, check=True
        )
    b = scores()
    try:
        print()
        print("\n".join(trace(b, args.tool - 1, args.every)))
    except ValueError as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
