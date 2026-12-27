"""Train matched one-head editors. See fair-protocol.md for the fixed design."""
import argparse
import json
from pathlib import Path
from statistics import mean

from model import DIM, Editor, F, candidates, fit, torch
from run import FULL, stream
from study import accuracy, evaluate, predict, select_controls, summarize, world

SEEDS = (211, 257, 307, 359, 401, 457)
STEPS = 250
OUT = Path(__file__).with_name("fair_results.json")


def propose(head, support, editor, resettable):
    """Return one committed head and the candidates for the training loss."""
    if head is None:
        options = support.new_zeros(len(support), 1, DIM)
    elif resettable:
        options = torch.stack((head, torch.zeros_like(head)), dim=1)
    else:
        options = head[:, None, :]
    edits, logits, _ = candidates(options, support, editor)
    chosen = edits[torch.arange(len(support)), logits.argmax(1)]
    return chosen.detach(), edits, logits


def fit_single(seed, batches, resettable):
    """Same initialization, optimizer and detached per-visit objective as model.fit."""
    torch.random.default_generator.manual_seed(seed)
    editor = Editor()
    opt = torch.optim.Adam(editor.parameters(), lr=0.005)
    for visits in batches:
        head, losses = None, []
        for v in visits:
            head, edits, logits = propose(head, v.support, editor, resettable)
            response = edits @ v.query.transpose(1, 2)
            cost = F.softplus(-response * v.answers[:, None, :]).mean(-1)
            losses.append((logits.softmax(1) * cost).sum(1).mean())
        opt.zero_grad()
        torch.stack(losses).mean().backward()
        opt.step()
    return editor.eval().requires_grad_(False)


def score_single(editor, resettable, visits, held):
    """At most one persistent head. Probe proposals never replace it."""
    def read(head, visit):
        changed, _, _ = propose(head, visit.support, editor, resettable)
        return changed, accuracy(predict(changed, visit.query), visit.answers)

    head, values, probes = None, [], []
    for i, v in enumerate(visits, 1):
        head, value = read(head, v)
        values.append(value)
        if i in (20, 32):
            probes.append(torch.stack([read(head, p)[1] for p in held]))
    ids = torch.stack([v.identity for v in visits])
    return summarize(torch.stack(values), ids, probes)


def run_seed(seed):
    # Store a single training draw so all three fits see the very same tensors.
    rng = stream(seed, 1)
    batches = [world(rng, 48, 3, 24)[0] for _ in range(STEPS)]
    bank = fit(seed, batches)
    single = fit_single(seed, batches, False)
    reset = fit_single(seed, batches, True)
    del batches

    with torch.inference_mode():
        params = select_controls(world(stream(seed, 2), 64, 5, 64)[0])
        visits, held = world(stream(seed, 3), 64, 10, 64, probes=True)
        scores = {
            "trained_single": score_single(single, False, visits, held),
            "resettable_single": score_single(reset, True, visits, held),
            "shared_single": score_single(bank, False, visits, held),
        }
        for name, mode in (("bank", FULL), ("hand_bank", "hand_fixed"), ("ridge", "ridge")):
            row, _ = evaluate(mode, bank if mode == FULL else None, params, visits, held)
            scores[name] = {key: row[key] for key in scores["trained_single"]}
    return {"ridge": params["ridge"], "hand_fixed": list(params["hand_fixed"]), "scores": scores}


def contrast(rows, left, right, minimum=None):
    """Strict seed wins. Only the two primary contrasts receive decisions."""
    gains = [round(row[left]["repeat"] - row[right]["repeat"], 5) for row in rows]
    wins = sum(gain > 0 for gain in gains)
    result = {"paired_pp": gains, "mean_pp": round(mean(gains), 5), "wins": wins}
    if minimum is not None:
        result.update(minimum_pp=minimum, passed=mean(gains) >= minimum and wins >= 5)
    return result


def report(by_seed):
    rows = [by_seed[str(seed)]["scores"] for seed in SEEDS]
    averages = {
        name: {k: round(mean(row[name][k] for row in rows), 5) for k in stats}
        for name, stats in rows[0].items()
    }
    return {
        "protocol": "fair-protocol.md",
        "seed_order": list(SEEDS),
        "steps_per_fit": STEPS,
        "training_visits_per_fit": STEPS * 48 * 3 * 4,
        "test_worlds_per_seed": 64,
        "primary_repeat": {
            "bank_minus_trained_single": contrast(rows, "bank", "trained_single", 2.),
            "bank_minus_hand_bank": contrast(rows, "bank", "hand_bank", 1.),
        },
        "descriptive_repeat": {
            "bank_minus_resettable_single": contrast(rows, "bank", "resettable_single"),
            "bank_minus_ridge": contrast(rows, "bank", "ridge"),
            "trained_minus_shared_single": contrast(rows, "trained_single", "shared_single"),
        },
        "means": averages,
        "by_seed": by_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", action="store_true", help="Create fair_results.json once.")
    action.add_argument("--verify", action="store_true", help="Recompute every score and decision.")
    args = parser.parse_args()
    if args.save and OUT.exists():
        parser.error("Results already exist. Use --verify for a read-only replay.")
    expected = json.loads(OUT.read_text(encoding="utf-8")) if args.verify else None
    by_seed = {}
    for seed in SEEDS:
        by_seed[str(seed)] = run_seed(seed)
        print(f"Seed {seed} complete.", flush=True)
    data = report(by_seed)
    if args.save:
        with OUT.open("x", encoding="utf-8", newline="\n") as fp:
            json.dump(data, fp, indent=2, allow_nan=False)
            fp.write("\n")
    elif data != expected:
        raise SystemExit("Replay differs from fair_results.json.")
    else:
        print("Reproduced all 36 rows, settings and paired comparisons.")
    for name, row in data["means"].items():
        print(f"{name:21} repeat {row['repeat']:.3f}%")
    for group in ("primary_repeat", "descriptive_repeat"):
        for name, row in data[group].items():
            outcome = "PASS" if row.get("passed") else "FAIL" if "passed" in row else "descriptive"
            print(f"{name:29} {row['mean_pp']:+.3f} pp, {row['wins']}/6 wins, {outcome}")


if __name__ == "__main__":
    main()
