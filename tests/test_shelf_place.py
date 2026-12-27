"""Synthetic checks of equal-dose placement and leave-one-document-out validation."""

import json
from math import comb
import unittest

import numpy as np

from shelf import place


class PlacementTest(unittest.TestCase):
    def test_cutoff_is_inclusive_and_lowest_available_index_breaks_ties(self):
        x = np.array([[0.5, 0.5, 0.1, 0.5], [0.0, 0.4, 0.2, 0.0], [0.1, 0.7, 0.8, 0.7]])
        original = x.copy()
        np.testing.assert_array_equal(place.routes(np.tile(x, (4, 1)), 0.5), [1, 0, 4] * 4)
        np.testing.assert_array_equal(place.routes(x, 0.5, hide=[0, 0, 2]), [2, 0, 2])
        np.testing.assert_array_equal(x, original)

    def test_exactly_one_dose_and_no_second_choice_for_a_shared_hit(self):
        routed = np.array([0, 1, 2, 4, 8])
        for mask in range(-1, 16):
            applied = place.effective(mask, routed)
            called = place.true_calls(mask, routed)
            self.assertEqual(called.dtype, np.bool_)
            for i, bit in enumerate(routed):
                written = {b for b in (1, 2, 4, 8) if mask >= 0 and mask & b}
                picked = {bit} if mask >= 0 and bit else set()
                self.assertEqual(applied[i], sum(written | picked))
                self.assertEqual(called[i], bool(picked - written))
        np.testing.assert_array_equal(place.effective(5, routed), [5, 5, 7, 5, 13])
        expected = [False, False, True, False, True]
        np.testing.assert_array_equal(place.true_calls(5, routed), expected)

    def test_hidden_owner_never_appears_even_in_the_all_shared_mask(self):
        # Give an unrealistically large benefit to self-use, detectable at every mask.
        loss = np.array([[0 if t & (1 << j) else 3 for t in range(16)] for j in range(4)])
        result = place.validation(loss, np.eye(4), 0.5)
        self.assertEqual(result["known_routes"], [1, 2, 4, 8])
        self.assertEqual(result["hidden_routes"], [0] * 4)
        self.assertEqual(result["known_scores"], [3] + [0] * 16)
        self.assertEqual(result["hidden_scores"], [3] * 17)
        self.assertEqual(result["scores"], [3] + [1] * 16)

    def test_rerank_after_hiding_and_compare_every_loss_to_an_explicit_set_union(self):
        rng = np.random.default_rng(290471)
        x = rng.uniform(-1, 1, (4, 4))
        np.fill_diagonal(x, 1)
        loss = rng.exponential(size=(4, 16))
        result = place.validation(loss, x, 0.1)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        expected = []
        for mask in range(-1, 16):
            total = 0.0
            for j in range(4):
                for seen, scale in ((True, 2), (False, 1)):
                    ids = [g for g in range(4) if seen or g != j]
                    leader = max(ids, key=lambda g: x[j, g])
                    selected = {g for g in ids if mask >= 0 and mask & (1 << g)}
                    if mask >= 0 and x[j, leader] >= 0.1:
                        selected.add(leader)
                    total += scale * loss[j, sum(2**g for g in selected)]
            expected.append(total / 12)
        np.testing.assert_allclose(result["scores"], expected, atol=1e-14, rtol=0)
        self.assertEqual(result["chosen"], int(np.argmin(expected)) - 1)
        self.assertEqual(result["simple"], min((-1, 0, 15), key=lambda m: expected[m + 1]))

    def test_ties_prefer_unchanged_then_fewer_writes_then_lowest_mask(self):
        loss = np.ones((4, 16))
        unchanged = place.validation(loss, np.eye(4), 0.5)
        self.assertEqual((unchanged["chosen"], unchanged["simple"]), (-1, -1))
        loss[:, 0] = 5
        local = place.validation(loss, np.ones((4, 4)), 0.5)
        self.assertEqual((local["chosen"], local["simple"]), (0, 0))
        # With a hidden self and no second match, at least two writes are
        # necessary to keep one active update in each hidden request.
        mixed = place.validation(loss, np.eye(4), 0.5)
        self.assertEqual((mixed["chosen"], mixed["simple"]), (3, 15))

    def test_same_size_controls_partition_all_nonnegative_masks(self):
        groups = [place.masks_of_size(n) for n in range(5)]
        for n, group in enumerate(groups):
            self.assertEqual(len(group), comb(4, n))
            self.assertEqual(sorted(group), list(group))
            self.assertTrue(all(mask.bit_count() == n for mask in group))
        self.assertEqual(sorted(sum(groups, ())), list(range(16)))

    def test_rejects_invalid_shapes_bits_and_nonfinite_inputs(self):
        s = np.eye(4)
        loss = np.ones((4, 16))
        for bad in (-1, 5, 1.5, True):
            with self.assertRaises(ValueError):
                place.masks_of_size(bad)
        for bad in (3, -1, 9, 16, 0.5, True):
            with self.assertRaises(ValueError):
                place.effective(2, [bad])
        for bad in (-2, 16, False, 1.1):
            with self.assertRaises(ValueError):
                place.true_calls(bad, [0, 1, 2])
        for bad in (s[:3], s[:, :3], s.ravel(), s * np.nan):
            with self.assertRaises(ValueError):
                place.validation(loss, bad, 0.5)
        for bad in (-loss, loss[:, :15], loss.T, loss * np.inf):
            with self.assertRaises(ValueError):
                place.validation(bad, s, 0.5)
        for bad in ([1, 2], [-1, 0, 1, 2], [4, 0, 1, 2], [0.5, 2, 1, 3]):
            with self.assertRaises(ValueError):
                place.routes(s, 0.5, hide=bad)
        for bad in (np.inf, np.nan, [0.5]):
            with self.assertRaises(ValueError):
                place.routes(s, bad)
