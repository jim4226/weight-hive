"""Install sampled parent/candidate pairs and compare full forwards to the cached computation.

Check the first two label-order histories. Each arm uses steps 1, 10, 20 and 30,
and the first accepted share and first saved specialist if they are different.
No validation answer key is needed.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from prospect import decide, physical as live, stream
from . import capture, design as d, play, predict, sources

TIMES = (0, 9, 19, 29)


def witness(model, m, histories, panel, order, j, fold, seed, rate, voter, archive, inputs, out):
    chosen = set()
    for arm, history in enumerate(histories):
        times = set(TIMES)
        for move in (d.SHARE, d.FORK):
            t = next((i for i, r in enumerate(history) if r.row[1] == move), None)
            if t is not None:
                times.add(t)
        for t in sorted(times):
            chosen.add((arm, t))
    responses = live.Answers()
    totals = dict(
        selected=len(chosen),
        installs=0,
        changed_installs=0,
        max_changed_weights=0,
        restores=0,
        menu_mismatch=0,
        deployed_mismatch=0,
        digits=0,
        wrong_digit=0,
        max_logit_difference=0.0,
    )
    offsets = np.array(live.ROWS)
    full = np.unpackbits(archive["answers"], axis=-1)
    for arm, t in sorted(chosen):
        step = histories[arm][t]
        row = step.row[:10]
        if row != archive["rows"][arm, t].tolist():
            raise ValueError("Physical comparison encountered another history")
        task = order[t]
        raw = capture.read(model, task, m)
        batch = live.Probe(
            tuple(capture.render(inputs[task], 48 + k, j) for k in offsets),
            raw["z"][j, 48 + offsets].astype("float64"),
            raw["r"][j, 48 + offsets].astype("float64"),
        )
        menu = stream.Report(*row[2:6]).scores()
        menus = (menu, (menu[0],) * 3)
        logits = [voter.logits(step.before, a) for a in menus]
        with live.installed(voter, step.before, None, totals):
            responses.compare(voter, step.before, None, batch, j, full[arm, j, t, 0, task, offsets])
            fresh = [live.forward(m, decide.prompts(a), m.digit_outputs) for a in menus]
            for x, y in zip(logits, fresh):
                totals["max_logit_difference"] = max(
                    totals["max_logit_difference"], float(np.abs(x - y).max())
                )
                totals["wrong_digit"] += int((x.argmax(1) != y.argmax(1)).sum())
                totals["digits"] += len(x)
        vote = decide.vote(*fresh)
        if decide.vote(*logits) != row[0]:
            raise ValueError("Did not reproduce stored vote")
        totals["menu_mismatch"] += int(vote != row[0])
        free = t - sum(r.row[1] == d.FORK for r in histories[arm][:t])
        action = d.actions(
            vote, row[7] - row[6], [row[9] - row[8]] * 4, free, d.coin(fold, seed, t, rate)
        )[arm]
        totals["deployed_mismatch"] += int(action != row[1])
        with live.installed(voter, step.candidate, None, totals):
            responses.compare(
                voter, step.candidate, None, batch, j, full[arm, j, t, 1, task, offsets]
            )
    totals["answer_check"] = asdict(responses)
    totals["samples"] = sorted(chosen)
    totals["restored"] = m.restored()
    if totals["installs"] != totals["restores"] or not totals["restored"]:
        raise ValueError("Failed to restore a weight patch")
    out.append(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=d.MODELS)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    model = args.model
    m = capture.load_machine(model, args.assets)
    voter = decide.Voter(m)
    rate = json.loads(d.CAL.read_bytes())[model]["coin"]
    limit = 0.02 * float(m.weight.double().norm()) / np.linalg.norm(voter.axis)
    inputs = sources.source("inputs")
    x, _ = predict.bank(model, m)
    y = np.array(sources.source("practice"), dtype="uint8")
    stamp = predict.fingerprint(model)
    proof = dict(
        model=model, prediction=stamp, timings=list(TIMES), rows=list(live.ROWS), checks=[]
    )
    with m.torch.inference_mode():
        for k, (fold, seed, j, panel, order) in enumerate(d.runs()):
            if k == 2:
                break
            archive = predict.load(model, k, stamp)
            histories = [
                play.run(
                    arm,
                    fold,
                    seed,
                    order,
                    j,
                    {i: x[i] for i in order},
                    {i: y[i] for i in order},
                    voter,
                    limit,
                    rate,
                )
                for arm in d.ARMS
            ]
            witness(
                model,
                m,
                histories,
                panel,
                order,
                j,
                fold,
                seed,
                rate,
                voter,
                archive,
                inputs,
                proof["checks"],
            )
    print(json.dumps(proof, allow_nan=False))
    if args.record:
        with (d.OUT / (model + "-physical.json")).open("xb") as f:
            f.write(d.data(proof))


if __name__ == "__main__":
    main()
