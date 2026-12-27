"""Verify real last-layer weight edits and compact head math, without test labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .calibrate import representation
from .compare import WIDTH
from .evaluate import support_indices
from .fastweights import call
from .heads import Heads
from .live_check import difference, merged
from .online import BLOCK, Learner, Parent
from .online_data import GROUPS, LABELS, FeatureReader, read_cache
from .online_eval import STREAM_SIZE
from .intent_data import REVISION, SEEDS, examples


def independent_linear(heads, hidden):
    """Score original Qwen states with an affine readout and one common divisor."""
    parent = heads.parent
    rows = parent.prototypes.astype(np.float64)
    for group, tool in enumerate(heads.tools.values()):
        for j, count in enumerate(tool.counts):
            if count:
                v = tool.sums[j].astype(np.float64) / count
                r = rows[group*WIDTH+j]+v/max(1e-12,np.linalg.norm(v))
                rows[group*WIDTH+j] = r/max(1e-12,np.linalg.norm(r))
    cosine_bias = -parent.center.astype(np.float64) @ rows.T
    divisor = np.linalg.norm(hidden-parent.center,axis=1,keepdims=True)
    return (hidden @ rows.T+cosine_bias)/np.maximum(divisor,1e-12)


def train_both(parent,train,y,seed):
    """Both clients get one bit about their own answer, never the other client's."""
    mlp, compact = Learner(parent), Heads(parent)
    ids = support_indices(seed,len(y),STREAM_SIZE)
    for j in range(0,len(ids),BLOCK):
        rows = ids[j:j+BLOCK]
        examples_ = train.select(rows)
        issued = mlp.begin(examples_)
        guesses = compact.begin(parent.embed(examples_))
        mlp.finish(issued.answer==y[rows])
        compact.finish(guesses==y[rows])
    return mlp,compact


def verify(root, cache, device, out):
    from .extract import encode, load
    import torch

    if out.exists():
        raise FileExistsError("provide a new JSON filename")
    decoder,gamma,anchors,train,test,_,_ = read_cache(cache)
    parent = Parent.create(decoder,gamma,anchors)
    y = np.array(examples(root,"train",LABELS)[1])
    texts = examples(root,"test",LABELS)[0]
    dev = torch.device(device)
    model,tok,letters = load(root,dev)
    weight = model.model.layers[-1].mlp.down_proj.weight
    details, rows = [],set()

    with torch.inference_mode():
        for seed in SEEDS:
            learner, compact = train_both(parent,train,y,seed)
            decisions = learner.predict(test)
            for g, name in enumerate(GROUPS):
                idx = int(np.flatnonzero((decisions.route==g)&decisions.invoked)[0])
                rows.add(idx)
                x = encode(tok,[texts[idx]],0,dev,LABELS)

                def forward():
                    return model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,letters].cpu().numpy()

                before = forward()
                with FeatureReader(model.model) as capture:
                    f = capture(x)
                t = learner.tools[name]
                update = torch.as_tensor(t.left,device=dev)@torch.as_tensor(t.right,device=dev)
                with merged(weight,update):
                    actual = forward()
                after = forward()
                estimated = decoder.logits(call(learner.tools,name,f))
                live_guess = int(actual[0, g*WIDTH:(g+1)*WIDTH].argmax()+g*WIDTH)
                initial = learner.predict(f)
                h = representation(decoder,gamma,f.residual)
                affine = independent_linear(compact,h)
                v = parent.embed(f)
                via_heads = compact.scores(v)
                compact_answer = int(compact.predict(v)[0])
                chosen = int(affine.argmax())
                slot = chosen//WIDTH
                if slot < len(GROUPS) and compact.call(GROUPS[slot],v)[0]!=chosen:
                    raise ValueError("individually called head disagrees")
                if not (np.array_equal(before,after) and
                        live_guess==decisions.answer[idx]==initial.answer[0] and initial.route[0]==g and
                        compact_answer==chosen and difference(affine,via_heads)<1e-5 and
                        difference(estimated,actual)<1e-3 and difference(before,actual)>1e-3):
                    raise ValueError(f"failed live check {seed} / {name}")
                details.append(dict(seed=seed, tool=name, row=idx, merged_label=live_guess,
                                    compact_label=compact_answer, edit_size=difference(before,actual),
                                    mlp_error=difference(estimated,actual), restore_error=difference(before,after),
                                    affine_error=difference(affine,via_heads)))
    report = dict(model_revision=REVISION, device=str(device), torch=str(torch.__version__),
                  selection="First called test index per topic for each of five streams",
                  comparisons=len(details), unique_requests=len(rows), rows=details)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8",newline="\n") as file:
        print(json.dumps(report,indent=2,allow_nan=False),file=file)
    print(len(details),"live checks on",len(rows),"distinct requests")
    for k in ("mlp_error","restore_error","affine_error"):
        print(k,max(r[k] for r in details))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets",type=Path,default=Path("assets"))
    cli.add_argument("--cache",type=Path,default=Path("cache/online"))
    cli.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    verify(args.assets,args.cache,args.device,args.out)
