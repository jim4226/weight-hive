"""Synthetic JSON-style records for the isolated shelf row audit."""

from copy import deepcopy
import unittest

from tools import audit_shelf_rows as audit


def example(mode="mixed", live=False):
    bits = [1, 2, 4, 8]
    known, hidden = bits, [2, 4, 8, 1]
    similarity = [[0.1] * 4 for _ in range(4)]
    for i in range(4):
        similarity[i][i] = 1.0
        similarity[i][(i + 1) % 4] = 0.77
    proposals = list(range(-1, 16))
    order = sorted(proposals, key=lambda m: (max(m, 0).bit_count(), m))
    losses = {
        "mixed": [4.0 - bool(m & 1) + 0.25 * (m & 14).bit_count() for m in range(16)],
        "leave": [4.0] * 16,
        "write": [5.0 - m.bit_count() for m in range(16)],
        "tools": [1.0 if m.bit_count() == 1 else 4.0 for m in range(16)],
    }[mode]

    def apply(mask, match, unavailable=0):
        if mask < 0:
            return 0
        return sum(b for b in bits if b != unavailable and (b & mask or b == match))

    a = [sum(losses[apply(m, b)] for b in known) / 4 for m in proposals]
    b = [sum(losses[apply(m, v, u)] for u, v in zip(known, hidden)) / 4 for m in proposals]
    scores = [(2 * x + y) / 3 for x, y in zip(a, b)]
    chosen, simple = {"mixed": (1, 15), "leave": (-1, -1), "write": (15, 15), "tools": (0, 0)}[mode]
    plan = dict(
        known_scores=a,
        hidden_scores=b,
        scores=scores,
        chosen=chosen,
        simple=simple,
        known_routes=known,
        hidden_routes=hidden,
    )
    val = dict(plan=plan, similarity=similarity, loss=[losses.copy() for _ in bits])
    routes = [1, 2, 0, 0, 4, 8] * 2
    weights, text, hybrid = [], [], []
    preview = [0, 4] * 6
    for i in range(12):
        table = [[480.0, 38, 0, 0]]
        for t in range(1, 16):
            hit = t == (8 if i < 6 else 4)
            table.append([96.0 if hit else 576.0, 39, 3, 2])
        weights.append(table)
        text.append([[480.002, 38, 0, 0]] + [[300.0, 40, 4, 2] for _ in bits])
        hybrid.append([250.0, 41, 4, 1] if preview[i] else [480.001, 38, 0, 0])

    decisions = dict(chosen=[chosen] * 12, simple=[simple] * 12)
    for name in ("online", "simple_online", "reactive"):
        candidates = [-1, 0, 15] if name == "simple_online" else order
        costs = {m: 4 * scores[m + 1] for m in candidates}
        path = []
        for i, bit in enumerate(routes):
            path.append(min(candidates, key=costs.get))
            for m in candidates:
                loss = weights[i][apply(m, bit)][0] / 96
                costs[m] = loss if name == "reactive" else costs[m] + loss
        decisions[name] = path

    def physical(mask):
        used = [weights[i][apply(mask, bit)] for i, bit in enumerate(routes)]
        return dict(
            mask=mask,
            targets=1152,
            calls=sum(mask >= 0 and apply(mask, b) != mask for b in routes),
            nll_sum=sum(x[0] for x in used) + 0.01,
            correct=sum(x[1] for x in used) - 1,
            winner_disagreements=2,
            max_abs_loss=0.0003,
            restored=True,
        )

    contact = None
    if live:
        contact = dict(chosen=physical(chosen), write=physical(15), tools=physical(0))
        contact["tools"].update(effective_tools=4, max_abs_effect_error=1e-6)
    return dict(
        validation=val,
        owner=[0, 0, *bits] * 2,
        routed=routes,
        nearest=[1, 2, 8, 2, 4, 8] * 2,
        lexical=bits * 3,
        temporary=list(range(12)),
        preview=preview,
        decisions=decisions,
        weights=weights,
        text=text,
        hybrid=hybrid,
        live=contact,
        delta_bytes=17_694_720,
    )


class ShelfRowTest(unittest.TestCase):
    def test_every_placement_kind_including_reused_live_configurations(self):
        for mode in ("mixed", "leave", "write", "tools"):
            for live in (True, False):
                with self.subTest(mode=mode, live=live):
                    row = example(mode, live)
                    original = deepcopy(row)
                    audit.check(row, 0.77, 6, live)
                    audit.check(row, 0.77, 7171, live)  # Seed is informational.
                    self.assertEqual(original, row)

    def test_invalid_routes_counts_shapes_and_timing(self):
        cases = [
            (("owner", 0), 1),
            (("routed", 0), 2),
            (("nearest", 2), 0),
            (("lexical", 0), 0),
            (("temporary", 0), 16),
            (("preview", 0), 3),
            (("weights", 0), []),
            (("weights", 0, 3, 0), float("nan")),
            (("weights", 0, 0), [480.0, 38, 1, 1]),
            (("weights", 0, 5), [300.0, 40, 42, 40]),
            (("text", 0, 0, 0), 501.0),
            (("text", 0, 1, 1), 41),
            (("hybrid", 0), [480.0, 38, 1, 1]),
            (("hybrid", 1), [480.0, 36, 0, 3]),
            (("delta_bytes",), 0),
            (("validation", "plan", "known_scores", 0), 3.0),
            (("validation", "plan", "hidden_scores", 16), 1.0),
            (("validation", "plan", "scores", 8), float("inf")),
            (("validation", "plan", "hidden_routes", 0), 1),
            (("validation", "plan", "simple"), 0),
            (("validation", "similarity", 0, 1), 0.769),
            (("validation", "loss", 0), [0.0] * 15),
        ]
        row = example()
        for name, path in row["decisions"].items():
            cases.append((("decisions", name, 6), -1 if path[6] != -1 else 0))
        for path, value in cases:
            copy = target = deepcopy(row)
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.check(copy, 0.77, 6)

    def test_physical_counts_and_reused_results(self):
        for kind, key, value in (
            ("chosen", "correct", 10),  # Must equal the reused write record.
            ("write", "calls", 1),
            ("tools", "calls", 12),
            ("tools", "effective_tools", 5),
            ("tools", "mask", -1),
            ("tools", "nll_sum", 1e5),
            ("tools", "restored", 1),
            ("tools", "targets", 1151),
            ("tools", "winner_disagreements", -1),
            ("tools", "max_abs_effect_error", float("inf")),
            ("tools", "max_abs_loss", -0.1),
        ):
            row = example("write", True)
            row["live"][kind][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check(row, 0.77, 6, check_live=True)
        for live in (True, False):
            with self.assertRaises(ValueError):
                audit.check(example(live=live), 0.77, 6, check_live=not live)
