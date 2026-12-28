"""Same-state accounting and secondary contrasts. Standard library only."""

from collections import Counter
from statistics import fmean

from . import plan
from .analysis import contrast, demand, integers, rate, rounded, scaled, utility
from .paired_plan import COMPARISONS, INITIAL, OFFERED, POLICIES

SCHEDULE = list(plan.runs())
P = len(POLICIES)
N = plan.N
B = 2 * plan.ORDERS
T = len(plan.STUDY)
SEEN = (plan.FOLDS - 1) * B


def validate_choices(log, totals):
    integers(log, (len(OFFERED), 44, 10), 16)
    for tag, rows in zip(OFFERED, log, strict=True):
        for i, row in enumerate(rows):
            move, action = row[:2]
            demand(move in range(3) and action in range(3), "Unknown action")
            if not i:
                demand(row[4:6] == row[8:10] == [0, 0], "Empty replay expected")
            if tag == "arithmetic":
                scores = utility(row[2:6])
                demand(move == scores.index(max(scores)), "Mismatched probe")
            if tag in ("broadcast", "isolate"):
                demand(move == action == (1 if tag == "broadcast" else 2), "Fixed arm drift")
            else:
                b, c, p, q = row[6:]
                okay = c > b and (move != 1 or q >= p)
                demand(action == (move if okay else 0), "Audit violation")
            totals[tag][action] += 1
            totals[tag]["veto"] += int(action != move)
            totals[tag]["offer" + str(move)] += 1


def validate_paired(row, first, j, chosen):
    for name, bound in (("scheduled", N), ("display_pair", 2 * N), ("contrast", N)):
        integers(row[name], (P, 5, 11), bound)
    integers(row["returning"], (P, 44), N)
    integers(row["back"], (P, 44), 2 * N)
    integers(row["hybrids"], (P, 2), 22 * N)
    integers(row["transition"], (P, 9), 11 * N)
    integers(row["teacher"], (2, 3), 22 * N)
    validate_choices(row["decisions"], chosen)
    for k, tag in enumerate(POLICIES):
        if tag in INITIAL:
            q = plan.TRAJECTORIES.index(tag)
            demand(row["scheduled"][k] == first["panel"][q], "Scheduled display mismatch")
            demand(row["returning"][k] == first["old"][q][2], "Missed return")
            want = [a + b for a, b in zip(*first["old"][q][2:4], strict=True)]
            demand(row["back"][k] == want, "State moved after testing")
        for a, b in zip(row["scheduled"][k], row["display_pair"][k], strict=True):
            demand(all(0 <= v - u <= N for u, v in zip(a, b)), "Impossible reverse count")
        demand(
            all(0 <= v - u <= N for u, v in zip(row["returning"][k], row["back"][k])),
            "Impossible return count",
        )
        for field in ("scheduled", "display_pair", "contrast"):
            initial = row[field][0][0]
            demand(row[field][k][0] == initial, "Different baselines")
            if tag == "isolate" or (tag == "constant" and field == "contrast"):
                demand(all(v == initial for v in row[field][k]), "Constant prediction drift")
        a = row["transition"][k]
        start, end = [sum(row["display_pair"][k][c]) for c in (0, -1)]
        demand(sum(a) == 11 * N, "Wrong transition count")
        demand(sum(v * (i // 3) for i, v in enumerate(a)) == start, "Wrong initial pairs")
        demand(sum(v * (i % 3) for i, v in enumerate(a)) == end, "Wrong terminal pairs")
    teacher = row["teacher"]
    demand(
        sum(s[0] for s in teacher) == 11 * N and all(max(s[1:]) <= 2 * s[0] for s in teacher),
        "Incorrect teacher denominator",
    )
    idx = POLICIES.index("distill")
    demand(teacher[1][0] == sum(row["contrast"][idx][0]), "Teacher not frozen")
    for m, stage in enumerate((0, -1), 1):
        demand(
            teacher[1][m] + 2 * teacher[0][0] - teacher[0][m]
            == sum(row["display_pair"][idx][stage]),
            "Inconsistent teacher decomposition",
        )


def accumulate(data, main):
    chosen = {tag: Counter() for tag in OFFERED}
    tables = {
        name: [[[0] * T for _ in plan.CHECKS] for _ in POLICIES]
        for name in ("scheduled", "display_pair", "contrast")
    }
    returned = {name: [[0] * T for _ in POLICIES] for name in ("returning", "back")}
    trans = [[0] * 9 for _ in POLICIES]
    hybrid = [[0] * 2 for _ in POLICIES]
    teacher = [[0] * 3 for _ in range(2)]
    for row, first, (_, _, j, panel, order) in zip(
        data["runs"], main["runs"], SCHEDULE, strict=True
    ):
        validate_paired(row, first, j, chosen)
        for name, tab in tables.items():
            for k, series in enumerate(tab):
                for b, vec in enumerate(series):
                    for key, v in zip(panel, row[name][k][b]):
                        vec[plan.STUDY.index(key)] += v
        for name, tab in returned.items():
            for k, vec in enumerate(tab):
                for key, v in zip(order, row[name][k]):
                    vec[plan.STUDY.index(key)] += v
        for name, out in (("transition", trans), ("hybrids", hybrid), ("teacher", teacher)):
            for k, vec in enumerate(out):
                for n, v in enumerate(row[name][k]):
                    vec[n] += v
    votes = {
        tag: dict(
            offered=[c["offer" + str(i)] for i in range(3)],
            deployed=[c[i] for i in range(3)],
            veto=c["veto"],
        )
        for tag, c in chosen.items()
    }
    return tables, returned, trans, hybrid, teacher, votes


def aggregate(data, main):
    demand(data["model"] == main["model"], "Model mismatch")
    tables, returned, trans, hybrid, teacher, votes = accumulate(data, main)
    stages = {}
    end = {}
    for name, tab in tables.items():
        d = B * N * (2 if name == "display_pair" else 1)
        stages[name] = {
            tag: [rate(sum(v), d * T) for v in rows] for tag, rows in zip(POLICIES, tab)
        }
        end[name] = {tag: scaled(rows[-1], d) for tag, rows in zip(POLICIES, tab)}
    for name, tab in returned.items():
        d = SEEN * N * (2 if name == "back" else 1)
        end[name] = {tag: scaled(v, d) for tag, v in zip(POLICIES, tab)}
        stages[name] = {tag: fmean(v) for tag, v in end[name].items()}
    original = scaled(tables["scheduled"][0][0], B * N)
    demand(
        original == scaled(tables["display_pair"][0][0], 2 * B * N),
        "Initial weighting depends on orientation",
    )
    panel = end["scheduled"]
    delta = {tag: contrast(v, original) for tag, v in panel.items()}
    dst = {tag: contrast(panel["distill"], panel[tag]) for tag in COMPARISONS}
    pieces = {}
    size = 2 * B * N * T
    for k, tag in enumerate(POLICIES):
        y0, y1 = [sum(tables["display_pair"][k][i]) for i in (0, -1)]
        mid, side = hybrid[k]
        # Direct switches, restored agreement and newly created splits.
        move = trans[k]
        direct = 2 * (move[2] - move[6])
        resolved = move[5] - move[3]
        split = move[1] - move[7]
        demand(direct + resolved + split == y1 - y0, "Transition identity failed")
        pieces[tag] = dict(
            moves=move,
            start=y0,
            end=y1,
            hybrid=[mid, side],
            total=rate(y1 - y0, size),
            consistent=rate(direct, size),
            resolved=rate(resolved, size),
            created=rate(split, size),
            midpoint=rate((mid - y0 + y1 - side) / 2, size),
            contrast=rate((side - y0 + y1 - mid) / 2, size),
        )
    w, r = teacher
    td = dict(wrong=w, right=r, right_pp=rate(r[2] - r[1], size), wrong_pp=rate(w[1] - w[2], size))
    demand(
        abs(td["right_pp"] + td["wrong_pp"] - pieces["distill"]["total"]) < 1e-8,
        "Incorrect teacher attribution",
    )
    return rounded(
        dict(**stages, transfer=pieces, choice=votes, teacher=td, delta=delta, against=dst)
    )
