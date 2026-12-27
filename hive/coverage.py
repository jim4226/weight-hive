"""Test protected per-topic heads over five fresh menus with one-bit feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import ACTIVE
from .evaluate import csv_out, support_indices
from .head_eval import CHECKS, update
from .heads import Heads
from .intent_data import SEEDS, examples, normalized
from .menus import menus
from .online import BLOCK, MIN_ROWS, Parent
from .online_data import read_cache
from .online_eval import STREAM_SIZE

POLICIES = ("frozen", "trust", "confirmed", "unguarded", "shuffled", "nearest", "labels")
RIVALS = ("frozen", "trust", "shuffled", "nearest")


class Nearest:
    """A memory baseline following its own answers and observing one bit per request."""
    def __init__(self, parent, **menu):
        self.frozen = Heads(parent, **menu)
        self.vectors = None
        self.y = np.empty(0, dtype=int)

    def predict(self, v):
        result = self.frozen.initial(v)
        active = result < ACTIVE
        if len(self.y) >= MIN_ROWS and active.any():
            result[active] = self.y[(v[active] @ self.vectors.T).argmax(1)]
        return result

    def add(self, v, issued, success):
        if success.dtype != np.bool_ or issued.shape != success.shape:
            raise ValueError("one bit per issued guess")
        keep = success & (issued < ACTIVE)
        if keep.any():
            new = v[keep]
            self.vectors = new if self.vectors is None else np.vstack([self.vectors,new])
            self.y = np.concatenate([self.y, issued[keep]])


def one_menu(root, path, num, names, metrics, rows, history):
    decoder, gamma, anchors, x, test, generated, info = read_cache(path, names)
    parent = Parent.create(decoder,gamma,anchors)
    train_text, train_y = examples(root, "train", names)
    texts, test_y = examples(root, "test", names)
    y, truth = np.asarray(train_y), np.asarray(test_y)
    train, query = parent.embed(x), parent.embed(test)
    active = truth < ACTIVE
    controls = ~active
    known = {normalized(q) for q in generated}
    overlap = np.array([normalized(q) in known for q in texts])
    for seed in SEEDS:
        ids = support_indices(seed, len(y), STREAM_SIZE)
        menu = dict(labels=names, groups=tuple(f"slot-{i+1}" for i in range(4)))
        bank = {p:Heads(parent,guard=(p!="unguarded"),**menu) for p in POLICIES if p!="nearest"}
        memory = Nearest(parent,**menu)
        for stop in range(BLOCK, STREAM_SIZE+1, BLOCK):
            group = ids[stop-BLOCK:stop]
            vec, gold = train[group], y[group]
            guesses = {}
            for p, heads in bank.items():
                mode = "confirmed" if p=="unguarded" else p
                guesses[p] = update(heads,vec,gold,mode)
            candidate = memory.predict(vec)
            memory.add(vec,candidate,candidate==gold)
            guesses["nearest"] = candidate
            for p, a in guesses.items():
                retained = len(memory.y) if p=="nearest" else int(sum(
                    int(t.counts.sum()) for t in bank[p].tools.values()))
                history.append(dict(menu=num, seed=seed, through=stop, method=p,
                                    correct=int((a==gold).sum()), count=len(a), retained=retained))
            if stop not in CHECKS:
                continue
            predictions = {p:h.predict(query) for p,h in bank.items()}
            predictions["nearest"] = memory.predict(query)
            # Diagnostic uses the same guarded evidence, bypassing only the final guard.
            predictions["bypass"] = bank["confirmed"].scores(query).argmax(1)
            word_set = {normalized(train_text[i]) for i in ids[:stop]}
            support = np.array([normalized(q) in word_set for q in texts])
            clean = active & ~overlap & ~support
            initial = predictions["frozen"]
            blocked = initial >= ACTIVE
            for p, a in predictions.items():
                if p not in ("bypass","unguarded") and np.any(a[blocked] != initial[blocked]):
                    raise ValueError("frozen control was changed")
                hit = a == truth
                metrics.append(dict(menu=num, seed=seed, support=stop, method=p,
                                    correct=int(hit[active].sum()),total=int(active.sum()),
                                    control_correct=int(hit[controls].sum()),control_total=int(controls.sum()),
                                    unique_correct=int(hit[clean].sum()),unique_total=int(clean.sum()),
                                    active_blocked=int((active & blocked).sum()),
                                    active_blocked_correct=int((active & blocked & hit).sum()),
                                    controls_fixed=int((controls & hit & (initial!=truth)).sum()),
                                    controls_broken=int((controls & ~hit & (initial==truth)).sum())))
            for i,k in enumerate(test_y):
                rows.append(dict(menu=num,seed=seed,support=stop,row=i,target=k,seen=int(support[i]),
                                 generated=int(overlap[i]),**{p:int(a[i]) for p,a in predictions.items()}))
    return info


def summarize(scores, n):
    selected = [r for r in scores if r["support"]==n]
    methods = (*POLICIES,"bypass")

    def by_menu(p, num, denom):
        grouped = [[r for r in selected if r["method"]==p and r["menu"]==j] for j in range(1,6)]
        if any({r["seed"] for r in g}!=set(SEEDS) or len(g)!=len(SEEDS) for g in grouped):
            raise ValueError("every menu needs five distinct seeds")
        return np.array([np.mean([r[num]/r[denom] for r in g]) for g in grouped])

    active = {p:by_menu(p,"correct","total") for p in methods}
    control = {p:by_menu(p,"control_correct","control_total") for p in methods}
    clean = {p:by_menu(p,"unique_correct","unique_total") for p in methods}

    def contrast(p,k):
        diff = active[p]-active[k]
        drop = float(np.mean(control[p]-control["frozen"]))
        rng = np.random.default_rng(20261227)
        sample = rng.choice(diff,size=(10_000,len(diff)),replace=True).mean(1)
        return dict(mean=float(diff.mean()), by_menu=diff.tolist(), wins=int((diff>1e-12).sum()),
                    interval=np.quantile(sample,[.025,.975]).tolist(), control_change_vs_frozen=drop,
                    win=bool(diff.mean()>=.02-1e-12 and (diff>1e-12).sum()>=4 and drop>=-.02-1e-12))

    pairs = {k:contrast("confirmed",k) for k in methods if k!="confirmed"}
    return dict(accuracy={p:float(a.mean()) for p,a in active.items()},
                control_accuracy={p:float(a.mean()) for p,a in control.items()},
                without_exact_matches={p:float(a.mean()) for p,a in clean.items()},
                by_menu={p:a.tolist() for p,a in active.items()}, differences=pairs,
                trust_vs_frozen=contrast("trust","frozen"), criterion=all(pairs[k]["win"] for k in RIVALS))


def run(root, cache, out):
    if out.exists():
        raise FileExistsError("use a fresh result folder")
    scores, rows, stream, meta = [], [], [], []
    for j,names in enumerate(menus(root), start=1):
        meta.append(one_menu(root,cache/f"menu-{j}",j,names,scores,rows,stream))
    results = {n:summarize(scores,n) for n in CHECKS}
    out.mkdir(parents=True)
    csv_out(out/"scores.csv",scores)
    csv_out(out/"predictions.csv",rows)
    csv_out(out/"feedback.csv",stream)
    (out/"summary.json").write_text(json.dumps({"summary":results,"runs":meta},indent=2)+"\n",
                                    encoding="utf-8")
    for n,x in results.items():
        print(n, {k:round(v*100,3) for k,v in x["accuracy"].items()})
        print("Confirmed", x["criterion"], "Trust",x["trust_vs_frozen"]["win"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/menus"))
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    run(opts.assets, opts.cache, opts.out)
