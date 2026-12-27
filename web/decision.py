"""Build a self-contained, no-network decision replay from numerical findings."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import re

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DEST = ROOT / "docs" / "when-to-call.html"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def percent(x):
    return f"{x:.2%}"


def sample(path, flag, key, baseline, always, limit, info):
    with (ROOT / path).open(newline="", encoding="utf8") as f:
        rows = sorted(csv.DictReader(f), key=lambda a: float(a["margin"]))
    points = []
    for a in rows:
        used = int(a[flag])
        expected = a[always] if used else a[baseline]
        if expected != a[key] or used != int(float(a["margin"]) <= limit):
            raise ValueError("Replay cannot reproduce an archived decision")
        points.append(
            [int(a["locale"]), int(a[baseline] == a["truth"]), int(a[always] == a["truth"]), used]
        )
    return dict(points=points, info=info)


def inputs():
    lock = read("results/forwarding/lock.json")
    reserve = sample(
        "results/forwarding/reserve.csv",
        "call",
        "selective",
        "shared",
        "always",
        lock["boundary"]["threshold"],
        "Fresh test · 2,448 messages. The specialist has a 25% vote. Its cutoff is the largest lead overturned on the first test.",
    )
    prior = sample(
        "results/scope/native.csv",
        "ask",
        "adaptive",
        "reuse",
        "always_same",
        lock["old"]["threshold"],
        "First test · 7,004 messages. The specialist has a 12.5% vote. The separately tuned always-on control used 25%.",
    )
    mix = {}
    for name, r in read("transfercase/results.json")["by_focus"].items():
        d = {}
        for k in ("base", "shared", "specialist"):
            own = r[k]["target_correct"] / r["target_requests"]
            other = (3 * r[k]["equal_business"] - own) / 2
            if min(own, other) < 0 or max(own, other) > 1:
                raise ValueError("Business rate out of bounds")
            d[k] = [own, other]
        mix[name] = d
    lock = read("results/speech/lock.json")
    order = read("results/speech/order.json")
    rounds = []
    for code, event in zip(lock["order"], order["centered"], strict=True):
        pick = ["leave", "write", "call"].index(event["placement"])
        if event["locale"] != len(rounds) or event["combined"][pick] != max(event["combined"]):
            raise ValueError("Mismatch between choice and score")
        rounds.append(
            dict(name=code, correct=event["correct"], pick=pick, scores=event["combined"])
        )
    return dict(reserve=reserve, prior=prior, mix=mix, rounds=rounds)


def option(key, label):
    return '<option value="' + escape(str(key), quote=True) + '">' + escape(label) + "</option>"


def table(rows):
    out = ""
    for k, t, u, marked in rows:
        tag = '<tr class="marked">' if marked else "<tr>"
        out += (
            tag
            + '<th scope="row">'
            + escape(k)
            + "</th><td>"
            + escape(t)
            + "</td><td>"
            + escape(u)
            + "</td></tr>"
        )
    return out


def render():
    s = read("results/forwarding/summary.json")
    archive = inputs()
    n = s["rows"]
    calls = s["calls"]["call"]
    stats = s["correct"]
    trial = s["comparisons"]["selective_minus_always"]
    if trial["disagree"] != 0 or s["comparisons"]["selective_minus_folded"]["disagree"] != 0:
        raise ValueError("The identity claim no longer matches the results")
    summary = read("results/scope/summary.json")["tasks"]
    one = summary["native"]
    me = one["comparisons"]["adaptive_minus_reuse"]
    change = s["comparisons"]["selective_minus_shared"]
    real = summary["conflict"]["methods"]
    error = one["comparisons"]["adaptive_minus_adaptive_permanent"]
    methods = []
    for label, method, num in [
        ("Ordinary pooled fit", "plain", "0"),
        ("Shared + rules", "shared", "0"),
        ("First rule", "previous", s["calls"]["previous_call"]),
        ("Change vote only", "weight_only", s["calls"]["previous_call"]),
        ("New rule", "selective", calls),
        ("Always call", "always", n),
        ("Precombined head", "folded", "0 extra"),
    ]:
        methods.append(
            (
                label,
                f"{num:,}" if isinstance(num, int) else num,
                f"{stats[method]:,} · {percent(stats[method] / n)}",
                method == "selective",
            )
        )
    times = read("results/forwarding/runtime.json")["by_batch_size"]["1"]
    us = {k: float(v["call_us"]["median"]) for k, v in times.items()}
    html = (WEB / "decision.html").read_text(encoding="utf8")
    replacements = {
        "CSS": (WEB / "decision.css").read_text(encoding="utf8"),
        "JS": (WEB / "decision.js").read_text(encoding="utf8"),
        "JSON": json.dumps(archive, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        "OPTIONS": "".join(
            option(i, c)
            for i, c in enumerate(["English · US", "Spanish · Spain", "German", "French"])
        ),
        "BUSINESSES": "".join(
            option(k, v)
            for k, v in {
                "curekart": "Curekart",
                "powerplay11": "Powerplay11",
                "sofmattress": "SOFMattress",
            }.items()
        ),
        "RATE": f"{calls / n:.1%}",
        "LEAD": f"One small model reached the same {n:,} decisions with {(1 - calls / n):.1%} fewer specialist calls. A simpler approach came within one correct answer.",
        "SCORE": f"{calls:,} calls. {stats['selective']:,} correct. Even the mistakes matched the always-on blend.",
        "METHODS": table(methods),
        "CONCLUSION": (
            f"Compared with the shared classifier and its local rules, the new rule fixed {change['fixed']} errors and introduced {change['broken']}. "
            f"The gain was {100 * change['change']:.2f} percentage points. The paired 95% interval ran from {100 * change['low']:.2f} to +{100 * change['high']:.2f}, so the accuracy gain is uncertain. "
            f"Keeping the old cutoff and changing just the specialist vote from 12.5% to 25% got one more right with {s['calls']['previous_call']} calls. It changed {s['comparisons']['selective_minus_weight_only']['disagree']} decisions compared with the full blend."
        ),
        "RUNTIME": (
            f"For one message, the median classification time was {us['selective']:.1f} µs with the new rule and {us['always']:.1f} µs when always calling. "
            f"Preparing one combined head per language took {us['folded']:.1f} µs at query time. Shared alone took {us['shared']:.1f} µs. All timings exclude Qwen encoding."
        ),
        "PRIOR": (
            f"On the first {one['cases']:,} messages the rule called {one['calls']['ask']:,} times. It fixed {me['fixed']} errors and broke {me['broken']} answers. "
            f"That gained {100 * me['change']:.2f} points over shared plus rules. It missed the one-point target and trailed the best always-on blend by 23 answers."
        ),
        "MECHANISM": "We increased the local vote to 25% and measured the largest lead it overturned on that first set. On new messages we skipped the second classifier above that lead. This test found no disagreements, but a future request can still overturn a larger lead.",
        "CONFLICT": (
            "In a simulation, we changed what 20 of the 60 intents should do across locales. "
            f"With local exceptions disabled, the same classifier got {percent(real['adaptive_permanent']['correct'] / one['cases'])} right. Restoring them raised accuracy to {percent(real['adaptive']['correct'] / one['cases'])}. "
            "We changed labels for the same messages. This isolates the value of a local rule in a constructed case."
        ),
        "ERROR": (
            "On the real labels the learner wrongly swapped two German smart-home actions. That swap still fixed "
            f"{error['fixed']} answers and broke {error['broken']}. A mistaken rule can increase test accuracy by compensating for other errors."
        ),
        "SPEECH": speech(archive["rounds"]),
    }
    for k, v in replacements.items():
        marker = "@@" + k + "@@"
        if html.count(marker) != 1:
            raise ValueError("Missing or repeated field " + k)
        html = html.replace(marker, v)
    if re.search(r"@@[A-Z]+@@", html):
        raise ValueError("Unfilled fields")
    return html.encode("utf8")


def speech(rounds):
    s = read("results/speech/summary.json")
    diag = read("results/speech/rotation.json")
    old = read("results/speech/retention.json")["policies"]["centered"]
    census = read("results/speech/enumeration.json")
    n = s["rows"]
    methods = []
    for label, key in [
        ("Unchanged", "initial"),
        ("Qwen · original", "self"),
        ("Qwen · adjusted", "centered"),
        ("Validation count", "count"),
        ("Local only", "call"),
        ("Share all", "write"),
    ]:
        source = diag if key == "centered" else s
        methods.append(
            (
                label,
                f"{source['calls'][key]:,}",
                percent(source["correct"][key] / n),
                key == "centered",
            )
        )
    memory = [
        (
            label,
            str(old[k]["old"]["pooled"]["changed"]),
            str(old[k]["old"]["routed"]["changed"]),
            k == "registered",
        )
        for k, label in [
            ("free", "None"),
            ("pooled", "Pooled only"),
            ("registered", "Both classifiers"),
        ]
    ]
    count = census["distribution"]["policies"]
    ref = census["references"]
    parts = {
        "ROUNDS": "".join(option(i, str(i + 1) + " · " + r["name"]) for i, r in enumerate(rounds)),
        "VOTERESULT": (
            f"Adjusted voting got {diag['correct']['centered'] - s['correct']['initial']} more answers right than doing nothing. "
            f"Sharing all 14 updates got {s['correct']['write'] - diag['correct']['centered']} more right than adjusted voting and made no specialist calls."
        ),
        "CHANCE": (
            f"We tried every way to assign eight shared changes, three local specialists and three skips. "
            f"Adjusted Qwen beat {ref['centered']['all']['lower'] / count:.1%} of those {count:,} assignments. Choosing the highest validation count beat {ref['count']['all']['lower'] / count:.1%}. "
            f"Even with access to the answers, the best placement with any mix of actions gained just {census['unrestricted']['best_correct'] - s['correct']['write']} over sharing all. This is a retrospective ceiling."
        ),
        "VOTES": table(methods),
        "OLD": table(memory),
        "PROTECTION": (
            "After Qwen’s adjusted vote, the shared weight change altered decisions on our earlier multilingual task. "
            "We redirected the update around the directions used by both old classifiers. "
            f"That preserved their decisions and all {n:,} new ones. The new change was {(old['registered']['norm_ratio'] - 1):.1%} larger in matrix norm. "
            "On 256 prompts, the protected edit still changed Qwen’s top next token four times."
        ),
    }
    html = (WEB / "speech.html").read_text(encoding="utf8")
    for key, value in parts.items():
        html = html.replace("@@" + key + "@@", value)
    return html


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    body = render()
    if a.check:
        if DEST.read_bytes() != body:
            raise SystemExit("Rebuild with python -I -S web/decision.py")
    else:
        DEST.write_bytes(body)
    print(DEST.name, len(body), "bytes")
