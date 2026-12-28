"""Rebuild every prospective statistic from the public integer records."""

import argparse
from collections import Counter
import json
import math
from statistics import fmean

import numpy as np
from . import design as d, verify

FIELDS = (
    "before",
    "immediate",
    "gain",
    "loss",
    "final",
    "base",
    "net",
    "swap",
    "swap_base",
    "swap_net",
)
OVERLAP = {"epistemic_reasoning", "question_selection", "timedial"}
STATIC = (*d.ARMS, *d.DIAGNOSTICS, "count_matched")
RESAMPLES = 10_000
SEED = 722901


def ratio(num, den):
    return num / den if den else None


def round6(x):
    if isinstance(x, dict):
        return {k: round6(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [round6(y) for y in x]
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(x):
            raise ArithmeticError("Nonfinite estimate")
        return round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def measurements(row, score):
    before, edit, _, _, _, _, final, base, swap, swap_base = score
    immediate = edit if row[1] else before
    return (
        before,
        immediate,
        immediate - before,
        immediate - final,
        final,
        base,
        final - base,
        swap,
        swap_base,
        swap - swap_base,
    )


def rates(n):
    return dict(
        arrivals=n["n"],
        shares=n["share"],
        forks=n["fork"],
        keeps=n["keep"],
        eligible=n["eligible"],
        eligible_shares=n["admitted"],
        conditional_pass=ratio(n["admitted"], n["eligible"]),
        no_exposure=n["no_exposure"],
        old_immune=n["immune"],
        immune_per_audit=ratio(n["immune"], n["audits"]),
        distinct_exposed=ratio(n["distinct"], n["audits"]),
        exposed_shares=n["exposed_shares"],
        harmful=n["harm"],
        fraction_harm=ratio(n["harm"], n["exposed_shares"]),
        strict=n["strict"],
        strict_harm=n["strict_harm"],
        strict_both=n["strict_both"],
        lost_keys=n["lost_keys"],
        helped_keys=n["helped_keys"],
    )


def observe(n, row, score, extra):
    free, _, immune, distinct = extra
    n["n"] += 1
    n[("keep", "share", "fork")[row[1]]] += 1
    if row[0] == d.SHARE and row[7] > row[6]:
        if free:
            n["eligible"] += 1
            n["admitted"] += int(row[1] == d.SHARE)
        else:
            n["no_exposure"] += 1
    if row[1] == d.SHARE and free:
        n["exposed_shares"] += 1
        n["lost_keys"] += score[4]
        n["helped_keys"] += score[5]
        n["harm"] += int(score[2] < 0)
        if row[9] > row[8]:
            n["strict"] += 1
            n["strict_harm"] += int(score[2] < 0)
            n["strict_both"] += int(score[2] < 0 and score[1] > score[0])
    n["immune"] += immune
    n["distinct"] += distinct


def same_state(sums, direct, log, counts, info):
    """Only the state of the original arm. Exact thinning matches accepted counts within history.

    Conditional on selecting k of m exchangeable opportunities uniformly, each
    has marginal acceptance k/m. Sum expected contributions without simulation.
    """
    tasks = counts[0]["tasks"]
    rows = log["rows"][0]
    eligible = [
        i
        for i, (r, (exposed, _, _, _)) in enumerate(zip(rows, info[0]))
        if exposed and r[0] == d.SHARE and r[7] > r[6]
    ]
    kept = sum(info[0][i][1][1] == d.SHARE for i in eligible)
    prob = kept / len(eligible) if eligible else 0.0
    for i, (row, z, aux) in enumerate(zip(rows, tasks, info[0])):
        free, votes, _, _ = aux
        current, earlier, panel = z[1] - z[0], z[2], z[3]
        if i in eligible:
            op, ex = votes[:2]
            direct[(op, ex, "n")] += 1
            direct[(op, ex, "new")] += current
            direct[(op, ex, "old")] += earlier
            direct[(op, ex, "negative")] += earlier < 0
            direct[(op, ex, "panel")] += panel
        for k, key in enumerate(STATIC):
            p = votes[k] if key != "count_matched" else (prob if i in eligible else votes[0])
            a = sums[key]
            a["n"] += 1
            if row[0] == d.FORK:
                a["new"] += current if p == d.FORK else 0
            elif row[0] == d.SHARE:
                a["share"] += p
                a["new"] += p * current
                a["old"] += p * earlier
                a["panel"] += p * panel
                if free:
                    a["exposed"] += p
                    a["harm"] += p * (earlier < 0)


def shadow_stats(a):
    den = d.TEST * a["n"]
    return dict(
        shares=a["share"],
        eligible_shares=a["exposed"],
        harm=a["harm"],
        gain=100 * a["new"] / den,
        earlier_loss=-100 * a["old"] / den,
        panel_per_edit=100 * a["panel"] / (den * d.PANEL),
    )


def weights():
    # Every selected cluster contains two mappings and all three policies.
    picks = np.random.default_rng(SEED).integers(d.ORDERS, size=(RESAMPLES, d.FAMILIES, d.ORDERS))
    w = np.stack([(picks == k).sum(2) for k in range(d.ORDERS)], axis=-1)
    return w.reshape(RESAMPLES, -1).astype(np.float64) / (d.FAMILIES * d.ORDERS)


def interval(means, w):
    vals = means.reshape(d.FAMILIES * d.ORDERS, 2).mean(1)
    lo, hi = np.quantile(w @ vals, [0.025, 0.975])
    return [float(vals.mean()), float(lo), float(hi)]


def compare(w, a, b, panel, target):
    fields = ("loss", "gain", "final", "net", "swap_net")
    ans = {}
    for f in fields:
        k = FIELDS.index(f)
        z = (a[:, :, k] - b[:, :, k]) * (-1 if f == "loss" else 1)
        mean = z.mean(axis=1)
        ans["protection" if f == "loss" else f] = dict(
            paired=interval(mean, w),
            mappings=[mean[j::2].mean() for j in (0, 1)],
            omit_three=z[target].mean(),
            panel_range=[v(mean.reshape(d.FAMILIES, -1).mean(1)) for v in (np.min, np.max)],
        )
    ans["unseen_net"] = interval(panel, w)
    ans["passed"] = bool(
        ans["protection"]["paired"][1] > 0 and ans["gain"]["paired"][1] > -d.TOLERANCE
    )
    return ans


def new_data():
    n = 2 * d.ORDERS * d.FAMILIES
    return dict(
        steps=np.empty((n, 3, d.N, len(FIELDS))),
        panel=np.empty((n, 3, 4)),
        cost=[Counter() for _ in d.ARMS],
        by_task=np.zeros((3, d.FAMILIES, len(FIELDS))),
        shadows={a: Counter() for a in STATIC},
        different=Counter(),
        ids=np.empty((n, d.N), dtype=int),
        copies=np.zeros((n, 3), dtype=int),
    )


def collect(k, spec, obj, log, counts, info):
    _, _, _, _, order = spec
    obj["ids"][k] = order
    same_state(obj["shadows"], obj["different"], log, counts, info)
    for arm, trace in enumerate(log["rows"]):
        cost = obj["cost"][arm]
        cost["audits"] += d.N - 1
        obj["panel"][k, arm] = [fmean(p) for p in counts[arm]["panel"]]
        obj["copies"][k, arm] = sum(row[1] == d.FORK for row in trace)
        for t, (row, z) in enumerate(zip(trace, counts[arm]["tasks"])):
            v = measurements(row, z)
            obj["steps"][k, arm, t] = v
            obj["by_task"][arm, order[t]] += v
            observe(cost, row, z, info[arm][t])


def summarize(m, obj, names, w):
    a = obj["steps"] * (100 / d.TEST)
    b = obj["panel"] * (100 / d.TEST)
    copies = obj["copies"]
    encounters = 2 * d.N * d.ORDERS
    task = obj["by_task"] * (100 / (d.TEST * encounters))
    n = len(a)
    width = {"large": 8960, "qwen": 4864, "smol": 2560}[m]
    keep = np.array([name not in OVERLAP for name in names])[obj["ids"]]
    if keep.sum() != 34 * encounters:
        raise ValueError("Wrong overlap selection")
    result = {}
    for i, label in enumerate(d.ARMS):
        means = a[:, i].mean(axis=(0, 1))
        if not np.allclose(means, task[i].mean(0)):
            raise ValueError("Inconsistent source weighting")
        result[label] = dict(
            **dict(zip(FIELDS, means)),
            panel=b[:, i].mean(0).tolist(),
            unseen_net=(b[:, i, -1] - b[:, i, 0]).mean(),
            **rates(obj["cost"][i]),
            mean_forks=copies[:, i].mean(),
            max_forks=copies[:, i].max(),
            patch_bytes=width * 8,
            mean_extra_kib=copies[:, i].mean() * width / 128,
            max_extra_kib=copies[:, i].max() * width / 128,
        )
    differences = {}
    for i, j in ((1, 0), (1, 2), (0, 2)):
        c = compare(w, a[:, i], a[:, j], b[:, i, -1] - b[:, j, -1], keep)
        field = task[i] - task[j]
        for name, sign, index in (("protection", -1, 3), ("gain", 1, 2), ("final", 1, 4)):
            vals = np.round(field[:, index] * sign, 10)
            c[name]["family_signs"] = [sum(vals > 0), sum(vals == 0), sum(vals < 0)]
            c[name]["family_median"] = np.median(vals)
        differences[d.ARMS[i] + "-" + d.ARMS[j]] = c
    discord = {}
    for x in (0, 1):
        for y in (0, 1):
            discord[str(x) + str(y)] = {
                k: obj["different"][x, y, k] for k in ("n", "old", "new", "negative", "panel")
            }
    shadow = {k: shadow_stats(v) for k, v in obj["shadows"].items()}
    for k, f in (("earlier_loss", "loss"), ("gain", "gain"), ("shares", "shares")):
        if not math.isclose(shadow["original"][k], result["original"][f], abs_tol=1e-9):
            raise ValueError("Original and diagnostic results are inconsistent")
    if not math.isclose(shadow["exposed"]["shares"], shadow["count_matched"]["shares"]):
        raise ValueError("Count match failed")
    return dict(
        histories=n,
        arms=result,
        paired=differences,
        fixed=shadow,
        discord=discord,
        tasks={
            name: {label: dict(zip(FIELDS, task[i, t])) for i, label in enumerate(d.ARMS)}
            for t, name in enumerate(names)
        },
    )


def compute():
    names = [k["name"] for k in json.loads((d.OUT / "tasks.json").read_bytes())["tasks"]]
    all_models = {m: new_data() for m in d.MODELS}
    for k, spec, m, log, counts, info in verify.audited():
        collect(k, spec, all_models[m], log, counts, info)
    w = weights()
    return round6(
        dict(
            protocol=d.digest(d.PAPER),
            seal=d.digest(d.OUT / "commitment.json"),
            resamples=RESAMPLES,
            seed=SEED,
            models={m: summarize(m, obj, names, w) for m, obj in all_models.items()},
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = compute()
    path = d.OUT / "summary.json"
    b = (json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if args.write and not path.exists():
        with path.open("xb") as f:
            f.write(b)
    if path.read_bytes() != b:
        raise ValueError("Unexpected public results")
    for m, r in report["models"].items():
        print(m)
        for a, n in r["arms"].items():
            print(
                " ",
                a,
                "loss, gain, final, new, writes, forks",
                *(n[k] for k in ("loss", "gain", "final", "unseen_net", "shares", "forks")),
            )
        for tag in ("exposed-original", "exposed-random"):
            c = r["paired"][tag]
            print(" ", tag, c["protection"]["paired"], c["gain"]["paired"], c["passed"])


if __name__ == "__main__":
    main()
