"""Reconstruct the retrospective replay diagnostic from released aggregate counts.

Run with Python 3.10+ and pass the repository root as the sole argument.
No model, third-party packages or local examples are required. The script is
independent of the inference runner. Checkpoints, prompts and original counts
themselves require separate verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean

VERSION = "wh-test-and-fork-1"
MODELS = ("qwen", "smol", "large")
CHECKED = 1
KEEP, SHARE, FORK = range(3)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def code(*parts):
    return hashlib.sha256("|".join(map(str, (VERSION, *parts))).encode("ascii")).digest()


@lru_cache(maxsize=None)
def schedule(fold, seed):
    ordered = sorted((k for k in range(5, 60) if (k - 5) % 5 != fold),
                     key=lambda k: code("stream", fold, seed, k))
    for_step = []
    for t in range(44):
        priorities = sorted((code("again", fold, seed, t, k, j), k)
                            for k in ordered[:t] for j in range(16))
        for_step.append([key for _, key in priorities[:16]])
    return ordered, for_step


def read(study, name):
    return json.loads((study / (name + ".json")).read_bytes())


def histories(study, model):
    logs = read(study, model + "-probes")
    outcomes = read(study, model + "-counts")
    for key in ("model", "protocol", "commitment"):
        check(logs[key] == outcomes[key], f"mismatched {key}")
    check(len(logs["runs"]) == 80, "schedule length")
    for i, (probe, result) in enumerate(zip(logs["runs"], outcomes["runs"], strict=True)):
        fold, seed, flip = i // 16, i // 2 % 8, i % 2
        order, replay = schedule(fold, seed)
        actions = probe["decisions"][CHECKED]
        before, after, final = result["old"][CHECKED][:3]
        panel = result["panel"][CHECKED]
        check(len(actions) == len(result["effects"]) == 44, "wrong number of offers")
        protected = set()
        stream = []
        for t, (decision, effect) in enumerate(zip(actions, result["effects"], strict=True)):
            vote, action, _, _, _, _, c0, c1, r0, r1 = decision
            current, earlier, exposed, unseen = effect
            check(exposed == t - len(protected), "exposed key count")
            masked = sum(key in protected for key in replay[t])
            check(abs(r1 - r0) <= len(replay[t]) - masked, "impossible replay change")
            allowed = c1 > c0 and (vote != SHARE or r1 >= r0)
            check(action == (vote if allowed else KEEP), "veto rule")
            check(after[t] - before[t] == (current if action else 0), "current outcome")
            if action == FORK:
                protected.add(order[t])
                check(after[t] == final[t], "frozen private answers")
            stream.append(dict(fold=fold, seed=seed, flip=flip, key=order[t], step=t + 1,
                               decision=decision, vote=vote, action=action, current=current,
                               earlier=earlier, exposed=exposed, panel=unseen, masked=masked,
                               strict=c1 > c0 and r1 > r0, replay_gain=r1 - r0))
        # Each exposed earlier task contributes to this sum once per shared edit.
        check(sum(final) - sum(after) == sum(x["earlier"] for x in stream if x["action"] == SHARE),
              "earlier changes must telescope to the final return counts")
        for j in range(4):
            interval = stream[11*j:11*(j+1)]
            check(sum(panel[j+1]) - sum(panel[j]) ==
                  sum(x["panel"] for x in interval if x["action"] == SHARE),
                  "shared changes must telescope to each held-out checkpoint")
        yield stream


def summarize(events):
    count = len(events)
    if count == 0:
        return dict(n=0)
    exp = sum(x["exposed"] for x in events)
    net = sum(x["earlier"] for x in events)
    panel = sum(x["panel"] for x in events)
    earlier = [x["earlier"] / x["exposed"] for x in events if x["exposed"]]
    changed = sum(x["earlier"] < 0 for x in events)
    return dict(n=count, loss=changed, pct=100*changed/count,
                tie=sum(x["earlier"] == 0 for x in events),
                loss_and_local_gain=sum(x["earlier"] < 0 < x["current"] for x in events),
                exposed=exp, masked_rows=sum(x["masked"] for x in events),
                masked=mean(x["masked"] for x in events), current_pp=100 * mean(
                    x["current"] for x in events) / 48,
                earlier_pp=(100 * net / (48 * exp) if exp else None),
                edit_pp=(100 * mean(earlier) / 48 if earlier else None),
                panel_pp=100 * panel / (count*48*11),
                later_component_pp=100 * net / (80*44*48),
                transfer_component_pp=100 * panel / (80*11*48),
                earlier_answers=net, panel_answers=panel)


def analyze(study, model):
    stats = read(study, model + "-stats")
    streams = list(histories(study, model))
    offers = [x for h in streams for x in h]
    shared = [x for x in offers if x["action"] == SHARE]
    strict = [x for x in shared if x["strict"]]
    all_strict = [x for x in offers if x["strict"]]
    ineligible = [x for x in shared if not x["exposed"]]
    ties = [x for x in shared if x["exposed"] and x["replay_gain"] == 0]
    check(len(shared) == len(strict) + len(ineligible) + len(ties), "audit partition")
    ref = stats["audit_groups"]["past_gain"]
    result = summarize(all_strict)
    check(result["n"] == ref["offers"], "all-candidate denominator")
    for key, benchmark in (("current_pp", "local"), ("earlier_pp", "prior"), ("panel_pp", "unseen")):
        check(math.isclose(result[key], ref[benchmark], abs_tol=1e-6), "all-candidate estimate")
    totals = summarize(shared)
    check(math.isclose(totals["later_component_pp"], stats["decomposition"]["checked"]["later"],
                       abs_tol=1e-6), "later component")
    check(math.isclose(totals["transfer_component_pp"], stats["contrasts"]["new checked - base"]["delta"],
                       abs_tol=1e-6), "panel component")
    # Plot all proposals for which the current audit improved, including
    # uninstalled ones. Each risk uses the counterfactual effect of sharing.
    candidates = [x for x in offers if x["exposed"] and x["decision"][7] > x["decision"][6]]
    bins = {}
    for gain in range(-4, 5):
        row = summarize([x for x in candidates if max(-4, min(4, x["replay_gain"])) == gain])
        bins[gain] = {k: row[k] for k in ("n", "loss", "pct", "earlier_pp")}
    check(sum(q["n"] for q in bins.values()) == len(candidates), "plot denominator")
    check(sum(q["n"] for gain, q in bins.items() if gain > 0) == len(all_strict),
          "positive replay bins")
    extra = {}
    if model == "large":
        example = streams[0][4]
        extra = {"example": example, "task": read(study, "tasks")["tasks"][example["key"]]["name"]}
    return {"all_if_shared_by_audit": bins, "strict_shared": summarize(strict), "ties_exposed": summarize(ties),
            "no_exposure": summarize(ineligible), "all_shared": totals, "all_strict": result,
            "strict_no_mask": summarize([x for x in strict if not x["masked"]]),
            "folds": [summarize([x for x in strict if x["fold"] == f]) for f in range(5)],
            "by_action": [summarize([x for x in offers if x["action"] == a]) for a in range(3)],
            **extra}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    directory = parser.parse_args().repository / "results" / "prospect"
    results = {model: analyze(directory, model) for model in MODELS}
    print(json.dumps(results, indent=2, allow_nan=False))
