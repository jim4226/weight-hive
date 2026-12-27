"""Generate the synthetic browser exercise, never the neural editor's weights."""
import argparse
import json
from pathlib import Path

from model import Bank, torch
from run import SEEDS, stream
from study import competition, predict, world


def build():
    # Same unseen world and validation-chosen constants used in the formal run.
    seed = SEEDS[0]
    data = Path(__file__).parent/"results"/"run.json"
    settings = json.loads(data.read_bytes())["seeds"][str(seed)]["validation_choices"]
    visits, _ = world(stream(seed, 3), 64, 10, 64)
    bank,single = Bank(64),Bank(64)
    cases, checks = [], []

    def slim(values):
        return [[round(float(x), 7) for x in a] for a in values.tolist()]

    with torch.inference_mode():
        for event in visits:
            w, _, (slot, fresh, evict) = competition("hand_fixed",event.support,bank,None,settings)
            baseline, _, _ = competition("single_fixed",event.support,single,None,settings)
            cases.append({"s":slim(event.support[0]),"x":slim(event.query[0]),
                          "y":[int(x>0) for x in event.answers[0]], "id":int(event.identity[0])})
            wins = [int((predict(weights,event.query)[0]==(event.answers[0]>0)).sum())
                    for weights in (w,baseline)]
            checks.append([int(slot[0]),bool(fresh[0]),bool(evict[0]),*wins])
    return dict(seed=seed,world=0,hand=settings["hand_fixed"],single=settings["single_fixed"],
                cases=cases,checks=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x",encoding="utf-8",newline="\n") as dest:
        json.dump(build(),dest,allow_nan=False,separators=(",",":"))
        dest.write("\n")
