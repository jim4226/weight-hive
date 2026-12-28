"""Self-transfer logic checked with synthetic, no-key draws."""

import unittest
import numpy as np

from prospect import edit, grade, paired_fit as fit, paired_grade as score
from prospect import paired_plan as cfg, paired_predict as infer, paired_summary as audit
from prospect import plan, predict
from prospect.stream import Report


class Vote:
    def choose(self, current, scores):
        # Deliberately sensitive to the current state.
        return int((sum(scores) + (current[1] > 0)) % 3)


def synthetic(seed=40, p=8):
    rng = np.random.default_rng(seed)

    def bank():
        return {
            k: edit.Views(rng.normal(size=(2, 48, p)), rng.normal(size=(2, 48))) for k in plan.STUDY
        }

    practice, query = bank(), bank()
    y = {k: rng.integers(2, size=48) for k in plan.STUDY}
    key = rng.integers(2, size=(55, 48))
    base = predict.static(practice, y, query, np.zeros((55, 2, 48), dtype="uint8"), 1.25)
    return practice, query, y, key, base


def previous(run, practice, query, y):
    _, _, j, panel, order = run
    n = len(plan.TRAJECTORIES)
    prev = dict(
        decisions=np.zeros((n, 44, 10), np.uint8),
        panel=np.zeros((n, 5, 11, 48), np.uint8),
        old=np.zeros((n, 5, 44, 48), np.uint8),
    )
    for ix, tag in enumerate(cfg.INITIAL):
        k = plan.TRAJECTORIES.index(tag)
        rows = prev["decisions"][k]
        for t, row in enumerate(rows):
            row[:2] = (t + ix) % 3
            row[6:8] = [2, 4]
        h = fit.reconstruct(tag, practice, None if tag == "blind" else y, order, j, 1.25, rows)
        old, novel = predict.history_predictions(h, query, panel, order, j)
        prev["panel"][k] = novel
        prev["old"][k, :4] = old
    return prev


def marks(prior, key, run):
    order = [plan.STUDY.index(k) for k in run[4]]
    panel = [plan.STUDY.index(k) for k in run[3]]
    return dict(
        old=grade.correct(key[order], prior["old"]), panel=grade.correct(key[panel], prior["panel"])
    )


class Paired(unittest.TestCase):
    def test_independent_primal_solution_and_order(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(2, 16, 9))
        u = rng.normal(size=9)
        raw = rng.normal(size=(2, 16))
        xs, dy = fit.support(edit.Views(x, raw))
        y = (raw[0] - raw[1]) / 2
        np.testing.assert_allclose(np.r_[y, -y] - raw.reshape(-1), dy)
        v = fit.solve(xs, dy, 100, u)
        gram = xs.T @ xs
        ridge = 0.01 * np.trace(gram) / 32
        primal = np.linalg.solve(gram + ridge * np.eye(9), xs.T @ dy + ridge * u)
        np.testing.assert_allclose(primal, v, rtol=1e-10)
        rx, ry = fit.support(edit.Views(x[::-1], raw[::-1]))
        np.testing.assert_allclose(fit.solve(rx, ry, 100, u), v)
        self.assertAlmostEqual(np.linalg.norm(fit.solve(xs, dy, 0.003, u)), 0.003)
        with self.assertRaises(ValueError):
            fit.support(edit.Views(x[:, :15], raw[:, :15]))

    def test_pooled_first_column_independent_of_labels_and_no_look_ahead(self):
        x, _, y, _, _ = synthetic()
        order = (9, 30)
        a = {i: x[i].part(slice(16)) for i in order}
        b = {i: y[i][:16] for i in order}

        def pool():
            return fit.pooled(a, b, order, (0, 1, 2), 0.7)

        first = pool()
        for val in b.values():
            val[:] = 1 - val
        changed = pool()
        for (w, c), (v, d) in zip(first, changed):
            self.assertEqual(c, d)
            np.testing.assert_allclose(w[:, 0], v[:, 0], rtol=0, atol=1e-13)
        self.assertFalse(np.allclose(first[-1][0][:, 1], changed[-1][0][:, 1]))
        a[30].score[:] = 12.0
        np.testing.assert_array_equal(changed[1][0], pool()[1][0])

    def test_hybrid_score_and_ties(self):
        x = np.array([[1.0, 2.0, 0.0, 5.0], [-1.0, 1.0, 0.0, 7.0]])
        np.testing.assert_array_equal(fit.choices(x), [[1, 1, 0, 1], [1, 0, 1, 0]])
        y = np.array([[2.0, 1.0, 0.0, 2.0], [-3.0, -1.0, 0.0, 4.0]])
        parts = fit.parts(x, y)
        for i, (a, b) in enumerate(((y, x), (x, y))):
            mid = a.mean(0)
            slope = (b[0] - b[1]) / 2
            np.testing.assert_array_equal(
                parts[i], fit.choices(np.array([mid + slope, mid - slope]))
            )

    def test_hidden_inputs_cannot_change_decisions_and_replay_drift_detected(self):
        x, q, y, key, base = synthetic()
        run = next(plan.runs())
        prev = previous(run, x, q, y)

        def execute():
            return infer.predict_one(run, x, y, q, 1.25, Vote(), prev, None)[0]

        a = execute()
        infer.verify(a, prev, base, run)
        numeric = score.counts(a, key, run)
        totals = {tag: audit.Counter() for tag in cfg.OFFERED}
        audit.validate_paired(numeric, marks(prev, key, run), run[2], totals)
        for k in run[3]:
            x[k].x[:] = 800
            y[k][:] = 1 - y[k]
        for v in q.values():
            v.score[:] = 300
        b = execute()
        np.testing.assert_array_equal(a["decisions"], b["decisions"])
        self.assertFalse(np.array_equal(a["panel"], b["panel"]))
        a["panel"][0, 1, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            infer.verify(a, prev, base, run)
        numeric["transition"][0][3] += 1
        with self.assertRaises(ValueError):
            audit.validate_paired(numeric, marks(prev, key, run), run[2], totals)

    def test_fixed_teacher_and_veto(self):
        x, _, _, _, _ = synthetic()
        with self.assertRaises(ValueError):
            fit.play("distill", {7: x[7]}, (7,), (((7, 1),),), 1, 0.7, Vote())
        self.assertEqual(Report(5, 10, 7, 5).accept(1), 0)
        self.assertEqual(Report(5, 10, 7, 5).accept(2), 2)
        self.assertEqual(Report(10, 10, 7, 5).accept(2), 0)
        m = x[7]
        want = (m.score[0] > m.score[1]).astype("uint8")
        np.testing.assert_array_equal(fit.target(m), want)
