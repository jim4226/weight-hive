"""Validation is label-free. Open fresh grading keys only after publishing the commitment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prospect import capture, plan, stream, tasks
from prospect.stream import FORK, SHARE

from . import fresh, learn, stats
from . import predict as run

OUT = Path("runs/probation")


def verify_history(tag, rows):
    if rows.shape != (44, 13):
        raise ValueError("Invalid number of decisions")
    for t, row in enumerate(rows):
        vote, decision = map(int, row[:2])
        check = stream.Report(*map(int, row[2:6]))
        audit = stream.Report(*map(int, row[6:10]))
        action, current, candidate = map(int, row[10:])
        if (
            np.min(row[2:10]) < 0
            or np.max(row[2:10]) > 16
            or (not t and row[[4, 5, 8, 9]].any())
        ):
            raise ValueError("Invalid practice count")
        if tag == "count" and vote != int(np.argmax(check.scores())):
            raise ValueError("Different arithmetic choice")
        if decision != learn.audit_action(tag, vote, audit):
            raise ValueError("Invalid initial decision")
        expected = decision
        if decision == SHARE and tag in learn.DELAY:
            expected = (
                SHARE if t < 43 and learn.promote(tag, current, candidate) else FORK
            )
        if action != expected:
            raise ValueError("Wrong terminal action")
        if t < 43 and (tag == "future" or (decision == SHARE and tag in learn.DELAY)):
            if min(current, candidate) < 0 or max(current, candidate) > 16:
                raise ValueError("Invalid next-task probe")
        elif current != -1 or candidate != -1:
            raise ValueError("Read future data prematurely")


def validate(data, spec, widths):
    _, _, _, panel, order = spec
    n = len(learn.NAMES)
    w = np.arange(run.SIZE)

    def allowed(keys):
        return w < np.array([widths.get(i, 0) for i in keys])[:, None]

    in_panel = allowed(panel)
    in_order = allowed(order)
    if (
        data["paths"].shape != (len(learn.POLICIES), 44, 13)
        or data["paths"].dtype != np.int16
    ):
        raise ValueError("Invalid path")
    if data["kept"].shape != (n, 44) or not np.isin(data["kept"], [0, 1]).all():
        raise ValueError("Invalid serving choices")
    for k, tag in enumerate(learn.POLICIES):
        rows = data["paths"][k]
        verify_history(tag, rows)
        ranks = {
            t: (int(z[3] - z[2] + z[7] - z[6]), t)
            for t, z in enumerate(rows)
            if z[10] == FORK
        }
        if learn.serving_set(ranks) != set(np.flatnonzero(data["kept"][k])):
            raise ValueError("Wrong deployment subset")
    if data["kept"][-2].sum() != 16 or data["kept"][-3].any() or data["kept"][-1].any():
        raise ValueError("Wrong control budget")
    for name, mask, shape in [
        ("probes", in_panel, (n, 5, 11, 32)),
        *[(k, in_order, (n, 44, 32)) for k in ("end", "cap", "parent", "first")],
    ]:
        a = data[name]
        if (
            a.dtype != np.uint8
            or a.shape != shape
            or a.max() > 2
            or not np.all((a != 2) == np.broadcast_to(mask, shape))
        ):
            raise ValueError("Incorrect padding " + name)
    restored = np.where(data["kept"][:, :, None], data["end"], data["parent"])
    if not np.array_equal(restored, data["cap"]):
        raise ValueError("Serving limit changed an eligible response")
    baseline = data["probes"][-3, 0]
    if not (
        np.all(data["probes"][:, 0] == baseline)
        and np.all(data["probes"][-3:] == baseline)
    ):
        raise ValueError("Cold start changed")
    for tag in ("base", "private", "fork", "local48"):
        h = learn.NAMES.index(tag)
        if not np.array_equal(data["first"][h], data["first"][-3]):
            raise ValueError("Arrival leakage")
    probes = data["shadows"]
    if probes.shape != (44, 2, 11, 32) or probes.dtype != np.uint8 or probes.max() > 2:
        raise ValueError("Invalid shadow")
    idx = learn.NAMES.index("probation")
    actual = baseline
    for t, row in enumerate(data["paths"][idx]):
        if row[1] == SHARE and t < 43:
            if not np.all((probes[t] != 2) == in_panel) or not np.array_equal(
                probes[t, 0], actual
            ):
                raise ValueError("Pre-promotion parent changed")
            if row[10] == SHARE:
                actual = probes[t, 1]
        elif np.any(probes[t] != 2):
            raise ValueError("Unexpected shadow")
        if t + 2 in plan.CHECKS and not np.array_equal(
            actual, data["probes"][idx, plan.CHECKS.index(t + 2)]
        ):
            raise ValueError("Checkpoint does not match all earlier promotions")


def score(model, truth, source):
    mat = np.full((55, 32), 3, dtype=np.uint8)
    sizes = []
    for i, k in enumerate(plan.STUDY):
        keys = truth.get(k, [])
        sizes.append(len(keys))
        mat[i, : len(keys)] = keys
    names = learn.NAMES
    data = {
        k: np.zeros((len(names), 55), dtype=np.int64)
        for k in ("end", "cap", "first", "parent")
    }
    data["panel"] = np.zeros((len(names), 5, 55), dtype=np.int64)
    actions = {
        k: dict(
            kept=0,
            shared=0,
            saved=0,
            eligible=0,
            rescued=0,
            admitted=0,
            pending=0,
            served=0,
        )
        for k in names
    }
    shadows = []
    for k, spec in enumerate(plan.runs(), 1):
        h = run.unpack(run.path(model, k))
        if run.seal.digest(h) != source["hashes"][k - 1]:
            raise ValueError("Forecast changed since commitment")
        panel = np.array(spec[3]) - 5
        timeline = np.array(spec[4]) - 5
        for key in ("end", "cap", "first", "parent"):
            data[key][:, timeline] += (h[key] == mat[timeline]).sum(-1)
        data["panel"][:, :, panel] += (h["probes"] == mat[panel]).sum(-1)
        shadow = []
        for a, tag in enumerate(names):
            z = actions[tag]
            z["served"] += int(h["kept"][a].sum())
            if tag in learn.CONTROLS:
                z["kept" if tag == "base" else "saved"] += 44
                continue
            for t, row in enumerate(h["paths"][a]):
                z[("kept", "shared", "saved")[row[10]]] += 1
                z["rescued"] += int(
                    row[0] == SHARE and row[1] == FORK and row[9] < row[8]
                )
                if tag in learn.DELAY and row[1] == SHARE and t == 43:
                    z["pending"] += 1
                if tag in learn.DELAY and row[1] == SHARE and t < 43:
                    z["eligible"] += 1
                    z["admitted"] += int(row[10] == SHARE)
                    if tag == "probation":
                        r = (h["shadows"][t] == mat[panel]).sum(-1)
                        shadow.append([int(row[10] == SHARE), *(r[1] - r[0]).tolist()])
        shadows.append(shadow)
    result = {
        tag: {key: arr[a].tolist() for key, arr in data.items()}
        for a, tag in enumerate(names)
    }
    return dict(
        model=model,
        forecasts=tasks.hashed(source),
        sizes=sizes,
        counts=result,
        movements=actions,
        probation_shadow=shadows,
    )


def grade():
    if run.LOCK.read_bytes() != run.manifest():
        raise ValueError("Publish and verify all three forecasts first")
    records = json.loads(run.LOCK.read_bytes())["experiments"]
    truth = fresh.answers()
    for model in run.MODELS:
        raw = score(model, truth, records[model])
        raw["commitment"] = capture.sha(run.LOCK)
        table = stats.scores(raw)
        run.write_once(OUT / (model + "-counts.json"), tasks.serialize(raw))
        run.write_once(OUT / (model + "-summary.json"), tasks.serialize(table))
        print(
            model, table["contrasts"]["probation-wait"], table["diagnostic"], flush=True
        )


if __name__ == "__main__":
    grade()
