"""Регрессионные проверки таблиц 7.2–7.4 и эталона 8.1."""
import unittest
import numpy as np
from report_series import reference, gap, variations
from problem import generate, loss, BUDGET, GOAL
from method import solve


class SeriesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.R = generate()
        cls.A = BUDGET*cls.R/GOAL

    def test_reference(self):
        raw, ref = reference(self.A, self.p)
        self.assertLess(gap(self.A, self.p, raw.x), 1e-7)
        self.assertLess(abs(gap(self.A, self.p, ref)), 1e-12)
        self.assertEqual(np.count_nonzero(ref), 77)
        self.assertAlmostEqual(loss(self.A, self.p, ref), .000272926833889, places=14)
        self.assertLess(np.linalg.norm(raw.x-ref), 1e-6)

    def test_steps_and_limit(self):
        cases = variations(100)
        self.assertEqual(len(cases), 6)
        for (name, opts), count in zip(cases, [495, 994, 259, 1000, 1056, 210]):
            with self.subTest(case=name):
                res = solve(self.A, self.p, **opts)
                self.assertEqual(res.steps, count)
                self.assertEqual(res.gap <= opts.get("tol", 1e-7), count != 1000)
        with self.assertRaises(RuntimeError):
            solve(self.A, self.p, max_steps=1)

    def test_penalty(self):
        penalties = [0, .01, .03, .05, .1, .2, .4, 1.]
        self.assertEqual([solve(self.A, self.p, v).steps for v in penalties],
                         [2401, 1441, 763, 495, 290, 183, 107, 57])

    def test_budget(self):
        for budget, count, rmse in zip([250, 400, 450, 500, 550, 600, 800],
                                       [270, 450, 473, 495, 646, 1004, 2630],
                                       [32.54, 7.59, 4.36, 3.81, 5.95, 9.04, 28.63]):
            res = solve(budget*self.R/GOAL, self.p)
            self.assertEqual(res.steps, count)
            err = budget*(self.R @ res.x)-GOAL*self.p
            self.assertAlmostEqual(np.mean(err**2)**.5, rmse, places=2)

    def test_scale(self):
        p, R = generate(n=800)
        counts = [solve(BUDGET*R[:, :n]/GOAL, p).steps for n in (50, 100, 200, 400, 800)]
        self.assertEqual(counts, [498, 495, 862, 1108, 1733])
