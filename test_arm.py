import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from analytic import inverse
from arm import HIGH, LOW, RADIUS, errors, forward, refine, residual, sample
from benchmark import load_starts, solve_pair, summary


class ArmTests(unittest.TestCase):
    def test_simulator_reference(self):
        q = sample(1, 2025)
        expected = [
            [
                0.06820048,
                -0.15656121,
                0.06194024,
                0.9922972,
                0.08639863,
                -0.08877806,
                0.12208897,
                -0.8034827,
                0.5826747,
                -0.02098935,
                -0.58902526,
                -0.807842,
            ]
        ]
        np.testing.assert_allclose(forward(q), expected, atol=5e-7)

    def test_jacobian(self):
        q = sample(32, 7)
        current, j = forward(q, jacobian=True)
        for idx, dx in enumerate(np.eye(5) * 1e-6):
            actual = residual(forward(q + dx), current) / 1e-6
            np.testing.assert_allclose(actual, j[:, :, idx], atol=3e-7)

    def test_rotation_and_units(self):
        goal = np.r_[
            [0.003, 0.004, 0], Rotation.from_euler("y", 90, degrees=True).as_matrix().T.flatten()
        ]
        identity = np.r_[np.zeros(3), np.eye(3).flatten()]
        np.testing.assert_allclose(errors(goal[None], identity[None]), [[5], [90]])

    def test_acceptance_and_limits(self):
        t = forward(sample(256, 10))
        q = sample(256, 9)
        computed = refine(t, q, 6)
        self.assertTrue(((LOW <= computed) & (computed <= HIGH)).all())

        def objective(q):
            d, a = errors(t, forward(q))
            return (d / 1000) ** 2 + (RADIUS * np.deg2rad(a)) ** 2

        self.assertTrue((objective(computed) <= objective(q) + 1e-12).all())

    def test_branch_order(self):
        q = sample(12, 30)
        pair = np.stack([sample(12, 13), q], axis=1)
        solution, index = solve_pair(forward(q), pair)
        np.testing.assert_array_equal(index, np.ones(12))
        np.testing.assert_allclose(solution, q, atol=1e-9)

    def test_analytic_roundtrip(self):
        t = forward(np.vstack([LOW, HIGH, sample(2000, 23)]))
        q, n = inverse(t)
        self.assertTrue((n > 0).all())
        self.assertTrue(((q >= LOW) & (q <= HIGH)).all())
        np.testing.assert_allclose(forward(q), t, atol=1e-9)

    def test_infeasible(self):
        t = forward(sample(2, 30))
        t[0, :3] = [2, 0, 0]
        t[1, 3:] = np.eye(3).flatten()
        q, n = inverse(t)
        self.assertTrue(np.isnan(q).all())
        self.assertFalse(n.any())

    def test_invalid_input(self):
        for invalid in (np.zeros((2, 6)), np.full((2, 5), np.nan), np.zeros((0, 5))):
            with self.assertRaises(ValueError):
                forward(invalid)
        with self.assertRaises(ValueError):
            refine(forward(sample(2, 0)), sample(1, 1))

    def test_thresholds(self):
        result = summary(np.array([1, 1.01, 1, 10]), np.array([1, 0.5, 1.01, 5]))
        self.assertEqual(result["pass_1mm_1deg"], 1)
        self.assertEqual(result["pass_10mm_5deg"], 4)

    def test_replay(self):
        import json

        folder = Path(__file__).with_name("results")
        c, _ = load_starts(folder / "starts.csv")
        t = forward(sample(len(c), 2025))
        q, _ = solve_pair(t, c)
        stats = summary(*errors(t, forward(q)))
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(stats["pass_1mm_1deg"], report["methods"]["pair_2"]["pass_1mm_1deg"])
        self.assertAlmostEqual(stats["mean_mm"], report["methods"]["pair_2"]["mean_mm"], places=6)


if __name__ == "__main__":
    unittest.main()
