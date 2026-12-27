"""Replay every seed and audit which rules last wrote the reused heads."""
import csv
import json
from pathlib import Path

from model import Bank, Editor, SLOTS, torch
from run import FULL, SEEDS, decisions, public_trace, run_seed, stream
from study import world


@torch.inference_mode()
def attribution(seed, state):
    """Exploratory readout. Finish all 40 decisions before using any rule ID."""
    net = Editor().eval()
    net.load_state_dict({key: torch.tensor(value) for key, value in state.items()})
    visits, _ = world(stream(seed, 3), 64, 10, 64)
    bank = Bank(64)
    events = []
    for v in visits:
        edits, choice, _ = bank.propose(v.support, net)
        events.append(bank.write(choice, edits[bank.rows, choice]))

    last_writer = torch.full((64, SLOTS), -1)
    matched = reused = 0
    for (slot, fresh, _), v in zip(events, visits):
        same = last_writer[bank.rows, slot] == v.identity
        matched += (same & ~fresh).sum().item()
        reused += (~fresh).sum().item()
        last_writer[bank.rows, slot] = v.identity
    return matched, reused


def main():
    if not __debug__:
        raise RuntimeError("Run the verifier without -O to enable its assertions")
    folder = Path(__file__).resolve().parent / "results"
    with (folder / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    replay = {}
    matches = reused = 0
    for seed in SEEDS:
        trace = {"seed": seed, "world": 0, "writes": []}
        replay[seed], details = run_seed(seed, trace)
        if seed == SEEDS[0]:
            assert public_trace(trace) == json.loads((folder / "trace.json").read_text(encoding="utf-8"))
        choices = json.loads(json.dumps(details["validation_choices"]))
        assert choices == meta["seeds"][str(seed)]["validation_choices"]
        hits, count = attribution(seed, trace["editor"])
        assert count == replay[seed][FULL]["reuse"]
        matches += hits
        reused += count
    assert decisions(replay) == meta["checks"]
    assert len(rows) == sum(map(len, replay.values()))
    assert len({(r["seed"], r["method"]) for r in rows}) == len(rows)
    for r in rows:
        for key, value in replay[int(r["seed"])][r["method"]].items():
            if key != "us_per_visit":
                assert abs(value - float(r[key])) < 1e-5, (r["seed"], r["method"], key)
    print(f"Reproduced {len(rows)} score rows, control choices, decisions and seed 11 trace.")
    print(f"Previous writer matched current rule on {matches}/{reused} reuses "
          f"({100 * matches / reused:.2f}%).")


if __name__ == "__main__":
    main()
