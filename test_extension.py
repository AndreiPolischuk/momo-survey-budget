"""Независимые проверки второго эксперимента. Достаточно NumPy."""
import unittest
import numpy as np
from experiments import scenarios
from problem import generate, SENIOR, BUDGET, GOAL, COST_PILOT
from method import solve


def exact_hit_rate(R, x, goal=500):
    """Вероятность достичь квоты из модели двух пуассоновских этапов.

    Для площадки j число событий пилота имеет среднее u_j = 5 r_j,
    каждое событие добавляет независимое число ответов со средним
    b_j = (B/5) x_j. Производящая функция итогового счётчика равна
    F(z) = exp(sum_j u_j (exp(b_j (z-1))-1)).
    Дифференцируем F, приравниваем коэффициенты степеней z и находим
    вероятности 0,...,goal-1. Этот расчёт не использует случайные числа.
    """
    u = COST_PILOT * R[SENIOR].sum(axis=0)
    b = BUDGET / COST_PILOT * x
    terms = np.exp(-b)
    v = np.empty(goal)
    v[0] = u @ terms
    for k in range(1, goal):
        terms *= b / k
        v[k] = u @ terms
    mass = np.zeros(goal)
    mass[0] = np.exp(v[0]-u.sum())
    deriv = np.arange(goal)*v
    for k in range(1, goal):
        mass[k] = (deriv[1:k+1] @ mass[k-1::-1])/k
    return 1-mass.sum()


class ExtensionChecks(unittest.TestCase):
    def test_simulation_vs_exact_distribution(self):
        p, R = generate()
        raw = solve(BUDGET*R/GOAL, p)
        results, plans = scenarios(p, R, raw)
        previous = -1.
        for row, plan in zip(results["rows"], plans):
            actual = row["hit_pct"]/100
            theoretical = exact_hit_rate(R, plan)
            se = np.sqrt(theoretical*(1-theoretical)/row["n"])
            self.assertLess(abs(actual-theoretical), 4*se)
            self.assertGreater(theoretical, previous)
            self.assertEqual(sum(row["hist"]), row["n"])
            self.assertLessEqual(row["certificate"], 1e-7)
            previous = theoretical

    def test_neutral_keeps_same_targets(self):
        p1, R1 = generate(seed=102)
        p2, R2 = generate(seed=102, online_bias=False)
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(R1.shape, R2.shape)
        self.assertFalse(np.allclose(R1, R2))
        self.assertTrue(np.all(R2.sum(axis=0)>=2.8))
        self.assertTrue(np.all(R2.sum(axis=0)<=5.6))


if __name__ == "__main__":
    unittest.main()
