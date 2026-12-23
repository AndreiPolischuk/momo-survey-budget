"""Запуск: python -m unittest discover -s tests -v"""
import unittest
import numpy as np
from experiments import repeat_report, sample_older
from method import project, solve, with_floor
from problem import generate, loss, gradient, report_metrics, BUDGET, GOAL, SENIOR
from run import integer_rubles


class CheckSurvey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.R = generate()
        cls.A = BUDGET*cls.R/GOAL
        cls.u = np.full(cls.A.shape[1], .01)
        cls.base = solve(cls.A, cls.p)

    def test_population(self):
        self.assertAlmostEqual(self.p.sum(), 1)
        self.assertAlmostEqual(self.p[SENIOR].sum(), .25)
        self.assertEqual(self.A.shape, (24, 100))
        self.assertTrue((self.A>=0).all())
        np.testing.assert_array_equal(self.R, generate()[1])

    def test_projection(self):
        np.testing.assert_allclose(project(np.array([-3, .7, .8])), [0, .45, .55])
        np.testing.assert_allclose(project(self.u), self.u)

    def test_finite_differences(self):
        z = np.random.default_rng(1729).dirichlet(np.ones(100))
        def f(y):
            return loss(self.A, self.p, y)
        h = 1e-5
        num = np.array([(f(z+h*e)-f(z-h*e))/(2*h) for e in np.eye(100)])
        g = gradient(self.A, self.p, z)
        self.assertLess(np.linalg.norm(num-g)/np.linalg.norm(g), 1e-8)

    def test_known_solution(self):
        sol = solve(np.eye(24), self.p)
        np.testing.assert_allclose(sol.x, (self.p+.05/24)/1.05, atol=1e-12)

    def test_equal_plan(self):
        m = report_metrics(self.R, self.p, self.u)
        self.assertAlmostEqual(m["total"], 2088.71, places=2)
        self.assertAlmostEqual(m["rmse"], 31.42, places=2)
        self.assertEqual(round(m["older"]), 304)

    def test_projected_solution(self):
        m = report_metrics(self.R, self.p, self.base.x)
        self.assertEqual(self.base.steps, 495)
        self.assertLessEqual(self.base.gap, 1.e-7)
        self.assertEqual(m["active"], 77)
        self.assertEqual(round(m["older"]), 481)
        self.assertAlmostEqual(m["total"], 2026.99, places=2)
        self.assertAlmostEqual(m["rmse"], 3.81, places=2)
        self.assertAlmostEqual(m["tv"], 1.58, places=2)
        self.assertTrue((self.base.x>=0).all())
        self.assertAlmostEqual(self.base.x.sum(), 1)
        self.assertAlmostEqual(loss(self.A, self.p, self.base.x), 0.000272926833889, places=10)

    def test_mirror(self):
        sol = solve(self.A, self.p, method="kl")
        self.assertEqual(sol.steps, 85294)
        self.assertLessEqual(sol.gap, 1.e-7)
        self.assertLess(np.linalg.norm(self.base.x - sol.x), 9.e-5)

    def test_main_waves(self):
        plain = solve(self.A, self.p, lam=0.)
        scores = repeat_report(self.p, self.R, [self.u, plain.x, self.base.x])
        np.testing.assert_allclose(scores["rmse"], [34.13, 16.94, 16.28], rtol=0, atol=.005)
        self.assertEqual(scores["wins"], 592)

    def test_rounding(self):
        rubles = integer_rubles(self.base.x)
        self.assertEqual(rubles.sum(), 500000)
        self.assertEqual(rubles[76], 24245)
        self.assertTrue((rubles>=0).all())

    def test_constrained_solutions(self):
        a = self.A[SENIOR].sum(axis=0)
        old = loss(self.A, self.p, self.base.x)
        for floor in (500,540,560):
            s = with_floor(self.A, self.p, floor, self.base)
            extra = a @ s.x - floor/GOAL
            self.assertGreaterEqual(extra, -1.e-12)
            self.assertLess(extra*GOAL, .0001)
            self.assertAlmostEqual(s.x.sum(), 1.)
            self.assertGreaterEqual(s.x.min(), 0.)
            self.assertGreater(s.multiplier, 0)
            g = gradient(self.A, self.p, s.x) - s.multiplier*a
            self.assertLess(g@s.x - g.min() + s.multiplier*extra, 1.e-8)
            new = loss(self.A, self.p, s.x)
            self.assertGreater(new, old)
            old = new

    def test_boundary_cases(self):
        s = with_floor(self.A, self.p, 300, self.base)
        np.testing.assert_allclose(s.x, self.base.x)
        with self.assertRaises(ValueError):
            with_floor(self.A, self.p, 10000, self.base)

    def test_sampling(self):
        sol = with_floor(self.A, self.p, 500, self.base)
        plans = [self.base.x, sol.x]
        first = sample_older(self.R, plans, repeats=10000)
        second = sample_older(self.R, plans, repeats=10000)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first.mean(axis=0), [480.729, 500], atol=2.)
        np.testing.assert_allclose((first>=500).mean(axis=0), [.318, .497], atol=.02)


if __name__ == "__main__":
    unittest.main()
