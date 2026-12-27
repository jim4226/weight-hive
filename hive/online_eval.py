"""Replay online Qwen learning with one answer, at most one bit, and no retries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import ACTIVE, paired_summary
from .evaluate import csv_out, support_indices
from .intent_data import SEEDS, examples, normalized
from .online import BLOCK, POLICIES, REPLAY, Learner, Parent
from .online_data import GROUPS, LABELS, read_cache

STREAM_SIZE = 384


def stream(agent, train, ids, y, seed):
    """Scorer reveals only a boolean vector to the learner, after its answers."""
    log = []
    for pos in range(0, len(ids), BLOCK):
        batch = ids[pos:pos+BLOCK]
        answers = agent.begin(train.select(batch))
        correct = answers.answer == y[batch]
        free = agent.policy in ("frozen", "self")
        agent.finish(None if free else correct)
        log.append(dict(seed=seed, policy=agent.policy, through=agent.visits,
                        correct=int(correct.sum()), count=len(batch),
                        calls=int(answers.invoked.sum()), bits=0 if free else len(correct),
                        retained=len(agent.labels), tools=len(agent.tools),
                        **agent.storage()))
    return log


def run(root: Path, cache: Path, dest: Path):
    if dest.exists():
        raise FileExistsError("use a new output folder")
    model, gamma, anchors, train, query, synthetic, info = read_cache(cache)
    parent = Parent.create(model, gamma, anchors)
    train_text, train_y = examples(root, "train", LABELS)
    query_text, query_y = examples(root, "test", LABELS)
    y = np.asarray(train_y)
    truth = np.asarray(query_y)
    active = truth < ACTIVE
    control = ~active
    compare = tuple(k for k in POLICIES if k not in ("self", "hive"))
    overlap = {normalized(s) for s in synthetic}
    matching = np.array([normalized(q) in overlap for q in query_text])
    logs, scores, rows, events, correct = [], [], [], [], {}
    for seed in SEEDS:
        ids = support_indices(seed, len(train_text), STREAM_SIZE)
        seen = {normalized(train_text[i]) for i in ids}
        known = np.array([normalized(q) in seen for q in query_text])
        unique = active & ~(matching | known)
        choices = {}
        for p in POLICIES:
            agent = Learner(parent, p)
            logs.extend(stream(agent, train, ids, y, seed))
            decision = agent.predict(query)
            choices[p] = decision.answer
            if p in ("hive", "self"):
                for name in GROUPS:
                    events.append(dict(seed=seed, policy=p, name=name,
                                       first_after=agent.births.get(name, "never")))
                choices[p+"_caller"] = decision.caller
            if p == "hive":
                for other in REPLAY:
                    choices["same_"+other] = agent.replay(other, query).answer
                assert np.array_equal(choices["same_centroid"], decision.caller)
        for name, out in choices.items():
            hit = out == truth
            correct.setdefault(name, []).append(hit)
            ref = choices["frozen"] if name not in ("hive","self") else choices[name+"_caller"]
            before = ref == truth
            scores.append(dict(seed=seed, method=name, correct=int(hit[active].sum()),
                               total=int(active.sum()), control_correct=int(hit[control].sum()),
                               control_total=int(control.sum()),
                               control_changed=int(((out != choices["frozen"]) & control).sum()),
                               unique_correct=int(hit[unique].sum()), unique_total=int(unique.sum()),
                               vs="adaptive_caller" if name in ("hive","self") else "frozen",
                               fixed=int((hit & active & ~before).sum()),
                               broke=int((~hit & active & before).sum())))
        for i, label in enumerate(query_y):
            rows.append(dict(seed=seed, row=i, target=label, generated=int(matching[i]),
                             support=int(known[i]), **{name:int(a[i]) for name,a in choices.items()}))
    arrays = {k:np.stack(v) for k,v in correct.items()}
    primary = paired_summary(arrays, truth, comparisons=compare, caller="frozen")
    auto = paired_summary({"hive":arrays["self"],"frozen":arrays["frozen"]},
                          truth, comparisons=("frozen",), caller="frozen")
    report = {"primary":primary, "self_as_hive_vs_frozen":auto,
              "unique_generations":len(overlap), "matches_to_synthetic":int(matching.sum()),
              "run":info}
    dest.mkdir(parents=True)
    for file, data in [("scores",scores),("predictions",rows),("feedback",logs),("births",events)]:
        csv_out(dest/(file+".csv"), data)
    (dest/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("Final accuracy", {k:round(v*100,3) for k,v in primary["accuracy"].items()})
    print("Holds up vs strongest comparison?", primary["win"])
    print("Self vs frozen?", auto["win"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/online"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.assets, args.cache, args.out)
