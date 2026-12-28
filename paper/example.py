"""Repeat the first three decisions from the paper on CPU, with real weight writes.

Run from the repository root. Only the first 16 fit rows use feature extraction.
The practice comparisons, votes, vetoes and final grades rerun the transformer.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hive import intent_data  # noqa: E402
from hive.online_data import FeatureReader  # noqa: E402
from prospect import capture, decide, edit, fetch, physical, plan, stream, tasks  # noqa: E402

# Sampling only these three files, without cross-task deduplication, happens
# to recover exactly these original examples. Fail closed if that changes.
SAMPLES = {
    59: "06c9bdffe7ba779c24a91b8b3913df6e01304954ccfdb8f268df8f5fca506918",
    48: "a8f11afa5b2d421fe2899264719e5c5bfc0275dbe1c8283429bc5c2641d2a33d",
    12: "cc1deb4cc09a0f9a695c46887eb3acedf09074e11f727a9629e2452263eca645",
}


def inputs(assets, download):
    catalog = json.loads(fetch.META.read_bytes())["tasks"]
    if download:
        for name, sha in intent_data.MODEL_FILES.items():
            intent_data.fetch(
                intent_data.BASE_URL + name, assets / intent_data.MODEL_DIR / name, sha
            )
        fetch.pool({catalog[i]["name"]: catalog[i]["blob"] for i in SAMPLES})
    units, practice, final = {}, {}, {}
    for i, pin in SAMPLES.items():
        entry = catalog[i]
        unit, labels = tasks.sample(
            tasks.read(entry["name"], entry["blob"]), entry["name"], []
        )
        if tasks.hashed([unit, labels]) != pin:
            raise ValueError(f"Samples changed in task {i}")
        units[i] = unit
        practice[i] = np.array(labels[:48])
        final[i] = np.array(labels[48:])
    return units, practice, final


def proposal(m, unit, y, u, limit, batch):
    # The sufficient statistics for ridge fitting are defined at initialization.
    m.restored()
    prompts = [capture.prompt(unit, i, 0) for i in range(16)]
    with FeatureReader(m.core) as read:
        f = [read(m.encode(prompts[i : i + batch])) for i in range(0, 16, batch)]
    view = edit.convert(
        {
            "z": np.concatenate([a.z for a in f])[None],
            "r": np.concatenate([a.residual for a in f])[None],
            "eps": m.eps,
            "d": m.d,
        }
    )
    return edit.propose(view, y, u, 0, limit)


def predict(voter, patch, log, questions, batch):
    m = voter.machine
    with physical.installed(voter, patch, None, log):
        scores = np.concatenate(
            [
                physical.forward(m, questions[i : i + batch], m.outputs)
                for i in range(0, len(questions), batch)
            ]
        )
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite A/B scores")
    return scores.argmax(axis=1)


def compare(voter, u, v, clones, log, probes, task, lo, units, practice, batch):
    # The fork changes only the current task. If a previous task already
    # owns a clone, both parent settings route its probes to that same clone.
    current = [(task, lo + off) for off in range(16)]
    groups = defaultdict(list)
    for old, off in probes:
        groups[old if old in clones else None].append((old, lo + off))

    def hits(patch, rows):
        prompts = [capture.prompt(units[k], i, 0) for k, i in rows]
        gold = [practice[k][i] for k, i in rows]
        return predict(voter, patch, log, prompts, batch) == gold

    common = current + groups.pop(None, [])
    fixed = sum(int(hits(clones[key], rows).sum()) for key, rows in groups.items())
    before, after = (hits(p, common) for p in (u, v))
    return stream.Report(
        int(before[:16].sum()),
        int(after[:16].sum()),
        int(before[16:].sum()) + fixed,
        int(after[16:].sum()) + fixed,
    )


def adapt(voter, units, practice, log, batch):
    m = voter.machine
    limit = 0.02 * float(m.weight.double().norm()) / np.linalg.norm(voter.axis)
    u = np.zeros(m.weight.shape[1], dtype=np.float64)
    fold, seed, flip, _, order = next(plan.runs())
    if flip or list(order[:3]) != list(SAMPLES):
        raise ValueError("Schedule changed")
    clones, records = {}, []
    for t, task in enumerate(order[:3]):
        v = proposal(m, units[task], practice[task][:16], u, limit, batch)
        probes = plan.replay(fold, seed, order, t)
        report = compare(
            voter, u, v, clones, log, probes, task, 16, units, practice, batch
        )
        s = report.scores()
        with physical.installed(voter, u, None, log):
            vote = decide.vote(
                *(
                    physical.forward(m, decide.prompts(k), m.digit_outputs)
                    for k in (s, (s[0],) * 3)
                )
            )
        audit = compare(
            voter, u, v, clones, log, probes, task, 32, units, practice, batch
        )
        action = audit.accept(vote)
        records.append([vote, action, *vars(report).values(), *vars(audit).values()])
        before = u
        if action == stream.SHARE:
            u = v
        elif action == stream.FORK:
            clones[task] = v.copy()
        choices = ("keep", "share", "fork")
        print(
            f"Task {task}   keep/share/fork scores {s}   vote {choices[vote]}   "
            f"audit {audit.new_parent} -> {audit.new_edit} on this task, "
            f"{audit.past_parent} -> {audit.past_edit} on replay   deploy {choices[action]}",
            flush=True,
        )
    return records, before, clones.get(order[2], u)


def grade(voter, log, unit, y, before, after, batch):
    def exam(patch, flip):
        prompts = [capture.prompt(unit, i, flip) for i in range(48, 96)]
        return (predict(voter, patch, log, prompts, batch) ^ flip) == y

    pre, post, swapped = exam(before, 0), exam(after, 0), exam(after, 1)
    return {
        "before": int(pre.sum()),
        "after": int(post.sum()),
        "reversed": int(swapped.sum()),
        "both": int((post & swapped).sum()),
    }


def check(record):
    # No published scores enter adaptation or grading.
    path = Path("results/prospect")
    index = plan.TRAJECTORIES.index("checked")
    states = json.loads((path / "qwen-probes.json").read_bytes())["runs"][0]
    counts = json.loads((path / "qwen-counts.json").read_bytes())["runs"][0]
    known = [counts["old"][index][stage][2] for stage in (0, 1, 3, 4)]
    if (
        record["offers"] != states["decisions"][index][:3]
        or [record["tweetqa"][x] for x in ("before", "after", "reversed", "both")]
        != known
    ):
        raise ValueError(
            "Different from the published run. Check software, device and precision."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument(
        "--fetch", action="store_true", help="Download the pinned model and three tasks"
    )
    p.add_argument(
        "--check", action="store_true", help="Compare live results with the paper"
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, help="New JSON file with counts only")
    args = p.parse_args()
    if Path.cwd().resolve() != ROOT or args.batch < 1 or args.threads < 1:
        p.error("Run at repository root with positive batch size and thread count")
    import torch

    torch.set_num_threads(args.threads)
    units, practice, final = inputs(args.assets, args.fetch)
    m = capture.start(args.assets, "cpu")
    voter, log = decide.Voter(m), Counter()
    with torch.inference_mode():
        offers, before, after = adapt(voter, units, practice, log, args.batch)
        result = grade(voter, log, units[12], final[12], before, after, args.batch)
    if (
        not m.restored()
        or log["restores"] != log["installs"]
        or not log["changed_installs"]
    ):
        raise RuntimeError("Bad write or restoration count")
    record = {
        "model": intent_data.MODEL,
        "device": "cpu",
        "precision": "float32",
        "batch": args.batch,
        "threads": args.threads,
        "tasks": list(SAMPLES),
        "offers": offers,
        "tweetqa": result,
        "writes": dict(log),
    }
    print(
        f"TweetQA / 48   before {result['before']}   after {result['after']}   "
        f"reversed {result['reversed']}   both {result['both']}"
    )
    print(f"Projection installs {log['installs']}, restored {log['restores']}")
    print(json.dumps(record))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            print(json.dumps(record, indent=2), file=f)
    if args.check:
        check(record)
        print("All three decisions, practice counts and four exam counts match.")


if __name__ == "__main__":
    main()
