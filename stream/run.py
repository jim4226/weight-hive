"""Run the fixed CPU protocol. Use --save NAME for a new local results folder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from model import fit, torch
from study import evaluate, select_controls, world

SEEDS = (11, 29, 47, 89, 131, 173)
METHODS = ("frozen", "mean", "ridge", "retrieve", "single_fixed", "single_learned",
           "hand_fixed", "hand_learned", "learned_fixed", "learned_learned", "known_id")
FULL = "learned_learned"
SIMPLE = ("hand_fixed", "retrieve", "ridge", "mean", "single_fixed")


def stream(seed, split):
    return torch.Generator(device="cpu").manual_seed(seed + split * 10000)


def run_seed(seed, trace=None):
    rng = stream(seed, 1)
    start = perf_counter()
    editor = fit(seed, (world(rng, 48, 3, 24)[0] for _ in range(250)))
    mid = perf_counter()
    with torch.inference_mode():
        params = select_controls(world(stream(seed, 2), 64, 5, 64)[0])
        end = perf_counter()
        visits, held = world(stream(seed, 3), 64, 10, 64, probes=True)
        results = {}
        for mode in METHODS:
            audit = trace["writes"] if trace is not None and mode == FULL else None
            results[mode], other = evaluate(mode, editor, params, visits, held, audit)
            if other:
                results["runner_up"] = other
        if trace is not None:
            trace["editor"] = {k: v.tolist() for k, v in editor.state_dict().items()}
    return results, {"fit_s": round(mid - start, 3), "tune_s": round(end - mid, 3),
                     "validation_choices": params}


def decisions(results):
    best = max(SIMPLE, key=lambda m: mean(r[m]["repeat"] for r in results.values()))
    checks = {}
    for question, control, minimum in [
            ("memory", "single_learned", 2.), ("conventional", best, 1.),
            ("routing", "hand_learned", 0.5), ("editing", "learned_fixed", 0.5)]:
        deltas = [r[FULL]["repeat"] - r[control]["repeat"] for r in results.values()]
        wins = sum(d > 0 for d in deltas)
        checks[question] = {"control": control, "gain_pp": round(mean(deltas), 5),
                            "wins": wins, "minimum_pp": minimum,
                            "passed": mean(deltas) >= minimum and wins >= 5}
    return checks


def public_trace(trace):
    """Keep the decisions and a checksum, without exporting trained checkpoints."""
    def checksum(x):
        payload = json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    writes = []
    for original in trace["writes"]:
        row = original.copy()
        weights = row.pop("written_weights")
        row["first_coefficient"] = weights[0]
        row["vector_sha256"] = checksum(weights)
        writes.append(row)
    return {"seed":trace["seed"], "world":trace["world"],
            "editor_sha256":checksum(trace["editor"]), "writes":writes}


def save(out, results, details, trace, checks):
    columns = ["seed", "method", *results[SEEDS[0]][FULL].keys()]
    with (out / "scores.csv").open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for seed, methods in results.items():
            for mode, metrics in methods.items():
                writer.writerow({"seed": seed, "method": mode, **metrics})
    for name, payload in (("run", {"seeds": details, "checks": checks}), ("trace", public_trace(trace))):
        with (out / (name + ".json")).open("x", encoding="utf-8", newline="\n") as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)
            fp.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", help="New folder name under stream/ for scores and an audit trace.")
    args = parser.parse_args()
    out = None
    if args.save:
        if Path(args.save).name != args.save or args.save in (".", ".."):
            parser.error("Use a single new folder name")
        out = Path(__file__).resolve().parent / args.save
        if out.exists():
            parser.error("Choose a new folder")
        out.mkdir()
    results, details = {}, {}
    trace = {"seed": SEEDS[0], "world": 0, "writes": []}
    for seed in SEEDS:
        results[seed], details[seed] = run_seed(seed, trace if seed == SEEDS[0] else None)
        print(f"Seed {seed} finished in {details[seed]['fit_s']} s training and "
              f"{details[seed]['tune_s']} s tuning controls.", flush=True)
    checks = decisions(results)
    if out is not None:
        save(out, results, details, trace, checks)
    columns = ("first", "repeat", "shift_new", "shift_repeat", "return", "overall", "forget_pp")
    print(f"{'method':17}" + "".join(f"{c:>13}" for c in columns))
    for mode in results[SEEDS[0]]:
        print(f"{mode:17}" + "".join(
            f"{mean(r[mode][c] for r in results.values()):13.3f}" for c in columns))
    for goal, row in checks.items():
        print(f"{goal:15} {row['gain_pp']:+.3f} pp vs {row['control']}, "
              f"{row['wins']}/6 wins, {'PASS' if row['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
