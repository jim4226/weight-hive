import unittest
from prospect import arrival, plan


class Arrivals(unittest.TestCase):
    def data(self):
        control = [[[10 + f] * 55 for _ in plan.STATIC] for f in (0, 1)]
        r = []
        for _, _, flip, _, order in plan.runs():
            before = [
                10 + flip + (t // 11) * (i == plan.STUDY[1])
                for t, i in enumerate(order)
            ]
            r.append(dict(old=[[before] for _ in plan.TRAJECTORIES]))
        return dict(controls=dict(correct=control), runs=r)

    def test_equal_per_task(self):
        d = arrival.curve(self.data(), "checked")
        self.assertEqual(d["min_visits"], 4)
        self.assertEqual(d["max_visits"], 28)
        for i in range(4):
            self.assertAlmostEqual(d["mean"][i], i * 100 / (55 * 48), 6)
            self.assertEqual(sum(d["counts"][i]), 880)
        self.assertAlmostEqual(d["late_minus_early"], 300 / (55 * 48), 6)

    def test_no_early_change(self):
        d = self.data()
        self.assertRaises(ValueError, arrival.curve, d, "fork")
        d["runs"][0]["old"][plan.TRAJECTORIES.index("checked")][0][0] += 1
        self.assertRaises(ValueError, arrival.curve, d, "checked")


if __name__ == "__main__":
    unittest.main()
