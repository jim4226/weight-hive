"""Synthetic six-order prompts, placement histories and aggregate score controls."""

from copy import deepcopy
import unittest

from tools import audit_vote as audit


ORDERS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def prompts(scores):
    # Deliberately add both a digit preference and an offset specific to each order.
    return [[scores[action] + digit * 5 + i for digit, action in enumerate(order)]
            for i, order in enumerate(ORDERS)]


def event(i, counts, winner, changed, centered):
    scores = [-1.0, -1.0, -1.0]
    scores[winner] = 2.0
    votes = prompts(scores)
    if centered:
        # The unchanged option would win without the matched control.
        votes = prompts([scores[0] + 10, *scores[1:]]) + prompts([10, 0, 0])
    return dict(locale=i, correct=counts, placement=audit.speech.OPTIONS[winner],
                votes=votes, combined=scores, edited_weights=changed)


def example():
    counts = [[10, 11, 11], [10, 10, 11], [10, 12, 10]]
    history = {
        "self": [
            dict(locale=i, digits=[0, 0, 0], choices=[0, 1, 2], correct=c,
                 placement="leave", maximizer=False, edited_weights=0)
            for i, c in enumerate(counts)
        ],
        "count": [
            dict(locale=0, placement="write", here=1.0, elsewhere=0.0),
            dict(locale=1, placement="call", here=2.0, elsewhere=-2.0),
            dict(locale=2, placement="leave", here=0.0, elsewhere=-1.0),
        ],
        "squared": [dict(locale=i, placement="leave", here=0.0, elsewhere=0.0) for i in range(3)],
    }
    record = dict(
        balanced=[event(i, c.copy(), 0, 0, False) for i, c in enumerate(counts)],
        centered=[
            event(0, counts[0].copy(), 1, 0, True),
            event(1, [11, 11, 13], 2, 47, True),
            event(2, [13, 12, 13], 1, 47, True),
        ],
    )
    return history, record


class VoteAuditTests(unittest.TestCase):
    def test_digit_bias_cancels_and_first_action_wins_close_ties(self):
        self.assertEqual(audit.decode(prompts([0, 0, 0]), False), (0, [0, 0, 0]))
        for lead, expected in ((0, 1), (5e-13, 1), (2e-12, 2)):
            winner, _ = audit.decode(prompts([0, 2, 2 + lead]), False)
            self.assertEqual(winner, expected)
        trial = prompts([10, 1, 4])
        self.assertEqual(audit.decode(trial, False)[0], 0)
        self.assertEqual(audit.decode(trial + prompts([10, 0, 0]), True)[0], 2)

    def test_bad_dimensions_and_nonfinite_controls(self):
        raw = prompts([1, 2, 3])
        for trial in (raw, raw * 3, raw + raw[:-1] + [[1, 2]],
                      raw + raw[:-1] + [[False, 1, 0]], raw + raw[:-1] + [[1, 2, float("nan")]]):
            with self.assertRaisesRegex(ValueError, "vote matrix"):
                audit.decode(trial, True)

    def test_count_control_path_six_orders_and_weight_trace(self):
        history, record = example()
        routes = audit.trace(history, record, 3)
        self.assertEqual(routes["balanced"], routes["self"])
        self.assertEqual(routes["centered"], ["write", "call", "write"])
        for i, change in (
            (0, dict(edited_weights=1)), (1, dict(edited_weights=0)),
            (2, dict(edited_weights=48)), (1, dict(correct=[10, 11, 13])),
            (1, dict(correct=[11, 12, 13])), (2, dict(correct=[13, 12, 1140])),
            (2, dict(combined=[-1, 2, 0])), (2, dict(placement="call")), (0, dict(locale=1)),
        ):
            bad = deepcopy(record)
            bad["centered"][i].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.trace(history, bad, 3)
        for i in range(12):
            bad = deepcopy(record)
            bad["centered"][0]["votes"][i][1] += 0.01
            with self.subTest(order=i), self.assertRaisesRegex(ValueError, "combined logits"):
                audit.trace(history, bad, 3)

    def test_three_locale_calls_and_paired_counts(self):
        routes = audit.trace(*example(), 3)
        codes = ("a", "b", "c")
        calls = dict(self=0, write=0, count=3, balanced=0, centered=3)
        correct = dict(self=6, write=6, count=6, balanced=6, centered=7)
        equal = dict(fixed=0, broken=0, disagree=0, change=0.0, low=0.0, high=0.0,
                     clusters=[[1, 0, 9]])
        gain = dict(fixed=1, broken=0, disagree=1, change=1 / 9, low=0.0, high=3 / 9,
                    clusters=[[1, 0, 8], [1, 1, 1]])
        prior = dict(rows=9, group_count=9, by_locale={c: dict(rows=3) for c in codes},
                     calls=calls.copy(), correct=correct.copy(),
                     comparisons={k: equal for k in ("self_minus_count", "self_minus_write",
                                                     "count_minus_write")})
        pairs = {tag + "_minus_" + k: deepcopy(row) for tag, row in
                 (("balanced", equal), ("centered", gain)) for k in audit.CONTROLS}
        result = dict(rows=9, calls=calls, correct=correct, comparisons=pairs)
        audit.check_scores(result, prior, codes, routes)
        for key, changed in (("calls", dict(calls, centered=6)), ("correct", dict(correct, count=5)),
                             ("correct", dict(correct, centered=8))):
            with self.assertRaises(ValueError):
                audit.check_scores({**result, key: changed}, prior, codes, routes)
        for change in (dict(fixed=0), dict(disagree=2), dict(low=0.4), dict(clusters=[[1, 0, 9]])):
            bad = deepcopy(result)
            bad["comparisons"]["centered_minus_self"].update(change)
            with self.assertRaises(ValueError):
                audit.check_scores(bad, prior, codes, routes)
