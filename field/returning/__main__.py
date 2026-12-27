"""Run or verify the offline paired HAPT study from the repository root."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from .study import CONTROLS, METHODS, np, run

ROOT = Path(__file__).parent


def summarize(settings, scores):
    if set(scores) != set(METHODS) or any(
        x.shape != (9, 2) or not np.all((x >= 0) & (x <= 1)) for x in scores.values()
    ):
        raise ValueError("Expected complete paired accuracies for nine people")
    present = {name: s[:, 0] for name, s in scores.items()}
    absent = {name: s[:, 1] for name, s in scores.items()}
    gain = {name: present[name] - absent[name] for name in METHODS}
    best = max(CONTROLS, key=lambda m: present[m].mean())
    margin = present["bank"] - present[best]
    absence = absent["bank"] - absent["fresh"]
    checks = {
        "reference_margin": int(margin.mean() >= 0.02 and (margin > 0).sum() >= 6),
        "history_helped": int(gain["bank"].mean() > 0 and (gain["bank"] > 0).sum() >= 6),
        "absence_limit": int(absence.mean() >= -0.01),
    }

    def pp(values):
        return round(float(values.mean()) * 100, 8)

    return {
        "training_people": 21, "test_people": 9, "pairs_per_person": 168,
        "query_windows": 630, "historical_labels": 72, "current_labels": 4,
        "history_bytes": {"frozen": 0, "fresh": 0, "pooled": 600, "bank": 3600,
                          "centers": 3600, "examples": 7200},
        "validation_choices": settings,
        "present_pct": {m: pp(present[m]) for m in METHODS},
        "absent_pct": {m: pp(absent[m]) for m in METHODS},
        "history_gain_pp": {m: pp(gain[m]) for m in METHODS},
        "bank_minus_control_present_pp": {m: pp(present["bank"] - present[m]) for m in CONTROLS},
        "bank_minus_control_history_gain_pp": {m: pp(gain["bank"] - gain[m]) for m in CONTROLS},
        "strongest_reference": {m: int(m == best) for m in CONTROLS},
        "bank_minus_reference_present_pp": pp(margin),
        "bank_present_wins": int((margin > 0).sum()),
        "bank_history_wins": int((gain["bank"] > 0).sum()),
        "bank_history_ties": int((gain["bank"] == 0).sum()),
        "bank_minus_fresh_absent_pp": pp(absence),
        "checks": checks, "passed": int(all(checks.values())),
    }


def table(scores):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([f"{m}_{condition}_pct" for m in METHODS for condition in ("present", "absent")]
                    + ["bank_history_gain_pp"])
    gain = scores["bank"][:, 0] - scores["bank"][:, 1]
    for i in np.argsort(gain, kind="stable"):
        writer.writerow([f"{value * 100:.8f}" for m in METHODS for value in scores[m][i]]
                        + [f"{gain[i] * 100:.8f}"])
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Existing folder with hapt.zip.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--save", action="store_true", help="Create results.json and scores.csv once.")
    actions.add_argument("--verify", action="store_true", help="Compare a new run to both saved files.")
    args = parser.parse_args()
    files = (ROOT / "results.json", ROOT / "scores.csv")
    if args.save and any(path.exists() for path in files):
        parser.error("Results already exist. Use --verify for a read-only replay.")
    settings, scores = run(args.cache)
    result = json.dumps(summarize(settings, scores), indent=2, allow_nan=False) + "\n"
    for path, text in zip(files, (result, table(scores))):
        if args.save:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        if args.verify and path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Replay differs from {path.name}")
    if args.verify:
        print("Reproduced settings, decisions, aggregate scores and all nine paired rows.")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
