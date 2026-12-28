"""Generate shared and supplied logits from the original, private reader caches."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from hive.intent_data import digest
from perspective import model, refit_study, refit_fit

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "results/refit_reader"


@dataclass
class Examples:
    common: np.ndarray
    readers: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    tools: np.ndarray


def read(stage):
    if stage not in ("tune", "test"):
        raise ValueError("Unknown split")
    orig, params, data = refit_fit.original((stage,))
    locked = json.loads((PRIOR / "lock.json").read_bytes())
    outcome = json.loads((PRIOR / "summary.json").read_bytes())
    if digest(PRIOR / "lock.json") != outcome["lock"]:
        raise ValueError("Earlier run drift")
    state = refit_study.verify(locked, 67, 28)
    items = data[stage]
    signature = orig["features"]["tune"] if stage == "tune" else outcome["features"]
    prior = locked["validation"] if stage == "tune" else outcome["methods"]
    scores, rows, ids, _ = refit_study.inputs(stage, items, orig, params, signature)
    target = model.ratings(items, 67, 28)
    if not np.array_equal(target.reader, ids) or not np.array_equal(target.row, rows):
        raise ValueError("Different judgments")
    common = scores[rows]
    refit_study.match(model.report(common, target.y), prior["blind"])
    expert = model.all_scores(common, ids, state)["all"]
    refit_study.match(model.report(expert, target.y), prior["all"])
    return Examples(common, ids, target.y, state["bias"], state["bank"])
