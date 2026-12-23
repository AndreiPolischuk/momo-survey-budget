"""Два опыта по 100 новых наборов площадок и 1 000 опросов на каждый набор."""
import numpy as np
from problem import generate, BUDGET, GOAL, COST_PILOT, report_metrics
from method import solve
from run import OUT, table


def wave_errors(p, R, plans, seed):
    """RMSE по всем группам и волнам для каждого фиксированного плана."""
    rng = np.random.default_rng(seed)
    sums = np.zeros(len(plans))
    weights = np.array(plans).T
    for _ in range(10):
        pilot = rng.poisson(COST_PILOT*R, size=(100, *R.shape))
        means = (BUDGET / COST_PILOT) * (pilot @ weights)
        wave = rng.poisson(means)
        sums += np.sum((wave - GOAL*p[None, :, None])**2, axis=(0, 1))
    return np.sqrt(sums/(1000*len(p)))


def repeat(online_bias):
    rows = []
    for seed in range(100, 200):
        p, R = generate(seed=seed, online_bias=online_bias)
        eq = np.full(R.shape[1], 1/R.shape[1])
        sol = solve(BUDGET*R/GOAL, p)
        m1, m2 = (report_metrics(R, p, x) for x in (eq, sol.x))
        e1, e2 = wave_errors(p, R, [eq, sol.x], seed+(5000 if online_bias else 6000))
        rows.append([seed, m1["rmse"], m2["rmse"], m1["older"], m2["older"], sol.steps, e1, e2])
    a = np.array(rows)
    print("С коэффициентами отчёта" if online_bias else "Без поправок на аудиторию")
    names = {1:"RMSE прогноза поровну", 2:"RMSE прогноза по модели", 3:"60+ поровну",
             4:"60+ по модели", 6:"RMSE в опросах поровну", 7:"RMSE в опросах по модели"}
    for j, name in names.items():
        print(name, "медиана, 10-й и 90-й процентили", np.quantile(a[:, j], [.5,.1,.9]).round(3))
    print("Число наборов, где прогноз для 60+ стал ближе к квоте",
          int((abs(a[:, 3]-500)>abs(a[:, 4]-500)).sum()))
    print("Число наборов со снижением ошибки в новых опросах", int((a[:, 7]<a[:, 6]).sum()))
    print("Медиана относительного снижения ошибки в опросах, %",
          round(float(100*np.median(1-a[:, 7]/a[:, 6])),2))
    OUT.mkdir(exist_ok=True)
    file = "repeat_original.csv" if online_bias else "repeat_neutral.csv"
    table(file, ["seed", "equal_rmse", "pg_rmse", "equal_60plus", "pg_60plus", "pg_steps",
                 "equal_wave_rmse", "pg_wave_rmse"], rows)


if __name__ == "__main__":
    repeat(True)
    repeat(False)
