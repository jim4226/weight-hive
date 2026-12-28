"""Follow-up for numerical discrepancies in the small-batch readback.

Keep the sampled states, offsets and decision record fixed. Reassemble each
12-prompt batch used in upstream feature collection, preserving prompt order.
No grading labels, refitting choices or selection of easier examples.
"""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from prospect import decide, edit, physical as live
from . import capture, design as d, predict, sources


def original_batches(machine, unit, j):
    prompts = [capture.render(unit, i, z) for z in (0, 1) for i in range(96)]
    lengths = machine.tokenizer(prompts, add_special_tokens=False)["input_ids"]
    order = np.argsort(list(map(len, lengths)), kind="stable")
    requested = {j * 96 + 48 + row for row in live.ROWS}
    for start in range(0, len(order), 12):
        batch = order[start:start + 12]
        picked = [(pos, int(idx % 96) - 48) for pos, idx in enumerate(batch) if idx in requested]
        if picked:
            yield [prompts[i] for i in batch], picked


def audit(model, root, assets):
    proof = json.loads((root / f"{model}-physical.json").read_bytes())
    stamp = predict.fingerprint(model)
    if proof["prediction"] != stamp or list(live.ROWS) != proof["rows"]:
        raise ValueError("Different prediction or sample")
    machine = capture.load_machine(model, assets)
    voter = decide.Voter(machine)
    limit = 0.02 * float(machine.weight.double().norm()) / np.linalg.norm(voter.axis)
    x, _ = predict.bank(model, machine)
    y = np.asarray(sources.source("practice"), dtype=np.uint8)
    inputs = sources.source("inputs")
    observations = []
    with machine.torch.inference_mode():
        for h, spec in enumerate(d.runs()):
            if h == 2:
                break
            j, order = spec[2], spec[-1]
            first = proof["checks"][h]
            raw = predict.load(model, h, stamp)
            archive = np.unpackbits(raw["answers"], axis=-1)
            checks = Counter()
            worst = 0.
            for a, rows in enumerate(raw["rows"]):
                u = np.zeros(x[order[0]].x.shape[-1], dtype=np.float64)
                for t, k in enumerate(order):
                    v = edit.propose(x[k].part(slice(0, 16)), y[k, :16], u, j, limit)
                    if [a, t] in first["samples"]:
                        batches = list(original_batches(machine, inputs[k], j))
                        src = capture.read(model, k, machine)
                        for w, patch in enumerate((u, v)):
                            with live.installed(voter, patch, None, checks):
                                for prompts, selected in batches:
                                    out = live.forward(machine, prompts, machine.outputs)
                                    checks["batches"] += 1
                                    for pos, row in selected:
                                        got = float(out[pos, 1] - out[pos, 0])
                                        change = src["z"][j, 48+row].astype(float) @ patch
                                        hidden = (src["r"][j, 48+row].astype(float)
                                                  + voter.axis * change)
                                        expect = ((hidden @ machine.d)
                                                  / np.sqrt(np.mean(hidden**2)+machine.eps))
                                        if not np.isfinite([got, expect]).all():
                                            raise ValueError("Invalid comparison")
                                        if (int(expect > 0) ^ j) != archive[a, j, t, w, k, row]:
                                            raise ValueError("Reconstruction changed")
                                        checks["rows"] += 1
                                        checks["changed"] += int((got > 0) != (expect > 0))
                                        worst = max(worst, abs(float(expect - got)))
                    if rows[t, 1] == d.SHARE:
                        u = v
            if checks["rows"] != first["answer_check"]["archived_rows"]:
                raise ValueError("Mismatched number of examples")
            for tag in ("installs", "restores", "changed_installs", "max_changed_weights"):
                if checks[tag] != first[tag]:
                    raise ValueError(f"Mismatched installations {tag}")
            observations.append(dict(checks, max_margin_error=worst))
            print(model, h, observations[-1], flush=True)
    if not machine.restored():
        raise ValueError("Projection was not restored")
    return d.data(dict(
        model=model, source=d.digest(root/f"{model}-physical.json"), capture_batch=12,
        observations=observations, code=d.digest(__file__),
    ))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=d.MODELS)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--root", type=Path, default=Path("runs/replaycheck"))
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    payload = audit(args.model, args.root, args.assets)
    if args.record:
        with (args.root / f"{args.model}-matched.json").open("xb") as f:
            f.write(payload)


if __name__ == "__main__":
    main()
