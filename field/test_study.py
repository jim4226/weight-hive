"""Synthetic and in-memory checks. No UCI download needed."""
from io import BytesIO
import unittest
from zipfile import ZipFile

if __package__:
    from . import study
else:
    import study

import numpy as np

hapt = study.hapt


class TestSplit(unittest.TestCase):
    def test_reject_overlapping_subjects(self):
        with ZipFile(BytesIO(), "w") as z:
            for name, ids in (("train", range(1, 22)), ("test", range(21, 30))):
                z.writestr(f"{name.title()}/subject_id_{name}.txt", "\n".join(map(str, ids)))
            with self.assertRaises(ValueError):
                hapt.split_ids(z)

    def test_no_crossing_boundaries_or_transitions(self):
        labels = [(1, 0, 261), (7, 261, 400), (2, 400, 530)]
        self.assertEqual(list(hapt.blocks(labels, 530)),
                         [(1, slice(1, 129)), (1, slice(129, 257)), (2, slice(401, 529))])
        for bad in ([(1, 5, 200), (2, 190, 350)], [(1, 0, 401)]):
            with self.assertRaises(ValueError):
                list(hapt.blocks(bad, 400))

    def test_features_are_window_local(self):
        windows = np.zeros((2, 128, 6))
        windows[0, :, :3] = [0, 3, 4]
        windows[1, :, 3:] = [6, 0, 8]
        values = hapt.features(windows)
        np.testing.assert_array_equal(values[:, 6:8], [[5, 0], [0, 10]])
        np.testing.assert_array_equal(values[:, 8:], 0)

    def test_feedback_only_from_first_recording_and_all_later_recordings_scored(self):
        y = np.tile(hapt.CLASSES, 3)
        recs = [(np.arange(18)[:, None], y),
                (np.full((3, 1), 100), y[:3]), (np.full((3, 1), 200), y[3:6])]
        (x, _), (query, targets) = hapt.episode(recs)
        np.testing.assert_array_equal(x.ravel(), np.arange(12))
        np.testing.assert_array_equal(query.ravel(), [100]*3 + [200]*3)
        np.testing.assert_array_equal(targets, hapt.CLASSES)
        with self.assertRaises(ValueError):
            hapt.episode(recs[:2])


class TestCorrection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.parent = study.fit((rng.normal(size=(60, 24)), np.tile(hapt.CLASSES, 10)), 0.01)
        self.data = [(rng.normal(size=(12, 24)), np.tile(hapt.CLASSES, 2)) for _ in range(6)]

    def test_online_correction_equals_batch_ridge_and_leaves_parent_untouched(self):
        before = self.parent.weights.copy()
        for x, y in (self.data[0], hapt.concatenate(self.data)):
            z = self.parent.design(x)
            target = np.eye(6)[y-1] - z @ before
            expected = np.linalg.solve(z.T @ z + 0.1*len(y)*np.eye(25), z.T @ target)
            tool = study.adapt(self.parent, (x, y), 0.1)
            np.testing.assert_allclose(tool.delta, expected, atol=1e-6)
            self.assertEqual(tool.delta.nbytes, 600)
            np.testing.assert_array_equal(tool(x), 1 + (z @ (before + expected)).argmax(1))
            self.assertEqual(tool(x[0])[0], tool(x)[0])
        np.testing.assert_array_equal(self.parent.weights, before)

    def test_malformed_feedback(self):
        x, y = self.data[0]
        for bad in ((x, y[:-1]), (x, y - 1), (x[:, 1:], y), (np.full_like(x, np.inf), y)):
            with self.assertRaises(ValueError):
                study.adapt(self.parent, bad, 1)

    def test_slot_renaming_does_not_change_predictions(self):
        episodes = list(zip(self.data[:3], self.data[3:]))
        direct = study.evaluate(self.parent, episodes, 1, 1)
        reverse = study.evaluate(self.parent, episodes[::-1], 1, 1)
        for arm in direct:
            np.testing.assert_allclose(direct[arm], reverse[arm][::-1])

    def test_decision_requires_mean_gain_wins_and_all_controls(self):
        scores = {a: np.full((9, 6), 0.5) for a in
                  ("shared", "personal", "pooled", "centroid", "wrong_person")}
        scores["personal"][:] = 0.53
        self.assertTrue(study.summarize(scores)["criterion_met"])
        scores["personal"][:] = 0.51
        self.assertFalse(study.summarize(scores)["criterion_met"])
        scores["personal"][:5], scores["personal"][5:] = 0.8, 0.5
        self.assertFalse(study.summarize(scores)["criterion_met"])
        scores["personal"][:] = scores["pooled"][:] = 0.8
        self.assertFalse(study.summarize(scores)["criterion_met"])
        del scores["pooled"]
        with self.assertRaises(ValueError):
            study.summarize(scores)


if __name__ == "__main__":
    unittest.main()
