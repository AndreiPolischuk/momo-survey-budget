"""Проверка расчётов из отчёта и новый опыт с нижней границей для возраста 60+."""
import numpy as np
from problem import BUDGET, GOAL, COST_PILOT, SENIOR, report_metrics, loss
from method import solve, with_floor

FLOORS = (0, 500, 540, 560)
REPEATS = 50000
SEED = 2029


def simulate_waves(p, R, plans):
    """Три плана в порядке «поровну», без штрафа, со штрафом. Раздел 8.2."""
    rng = np.random.default_rng(2028)
    values = np.empty((1_000, len(plans), len(p)), dtype=int)
    for k in range(len(values)):
        new_R = rng.poisson(COST_PILOT * R) / COST_PILOT
        for j, x in enumerate(plans):
            values[k, j] = rng.poisson(BUDGET * (new_R @ x))
    return values, np.mean((values - GOAL*p)**2, axis=2)


def repeat_report(p, R, plans):
    values, mse = simulate_waves(p, R, plans)
    shares = values / values.sum(axis=-1, keepdims=True)
    return dict(rmse=np.sqrt(mse.mean(axis=0)).tolist(),
                tv=(50*np.abs(shares-p).sum(axis=2).mean(axis=0)).tolist(),
                wins=int(np.sum(mse[:, 2] < mse[:, 1])))


def sample_older(R, plans, *, repeats=REPEATS, seed=SEED):
    """Только число респондентов 60+. Сумма независимых пуассоновских
    счётчиков тоже пуассоновская. Шесть групп можно объединить до симуляции.
    В каждом повторе прогноз по площадке один для всех планов. Фактический
    набор, как в отчёте, для разных планов генерируется независимо.
    """
    pilots, responses = np.random.SeedSequence(seed).spawn(2)
    rng_pilot, rng_count = np.random.default_rng(pilots), np.random.default_rng(responses)
    r = R[SENIOR].sum(axis=0)
    outcomes = np.empty((repeats, len(plans)), dtype=np.int64)
    for start in range(0, repeats, 2_000):
        stop = min(start + 2_000, repeats)
        pilot = rng_pilot.poisson(COST_PILOT * r, size=(stop-start, R.shape[1]))
        intensities = (BUDGET / COST_PILOT) * (pilot @ np.asarray(plans).T)
        outcomes[start:stop] = rng_count.poisson(intensities)
    return outcomes


def scenarios(p, R, base):
    """Меняем только порог прогноза для людей 60 лет и старше."""
    A = BUDGET * R / GOAL
    sols = [with_floor(A, p, k, base) for k in FLOORS]
    plans = [s.x for s in sols]
    outcomes = sample_older(R, plans)
    bins = np.arange(250, 811, 10)
    rows = []
    for k, (floor, sol) in enumerate(zip(FLOORS, sols)):
        x = sol.x
        y = outcomes[:, k]
        metrics = report_metrics(R, p, x)
        # Сопоставляем с расходами исходного оптимизированного плана.
        moved = BUDGET*1000 * np.abs(x - base.x).sum()/2
        hist = np.histogram(y, bins=bins)[0]
        # Два крайних столбца включают хвосты, если они возникли.
        hist[0] += np.count_nonzero(y < bins[0])
        hist[-1] += np.count_nonzero(y >= bins[-1])
        assert hist.sum() == len(y)
        close = (hist[bins[:-1] >= 500].sum() == np.count_nonzero(y >= 500))
        assert close
        # Зазор для задачи с порогом: к зазору внутренней минимизации
        # добавляем множитель, умноженный на запас по активной квоте.
        slack = metrics["older"] - floor if floor else 0.
        cert = sol.gap + sol.multiplier * slack / GOAL
        rows.append(dict(floor=floor, **metrics, loss=loss(A, p, x),
                         moved=moved, hits=int((y>=500).sum()), n=len(y),
                         hit_pct=100*float((y>=500).mean()), realized_mean=y.mean(),
                         certificate=cert, multiplier=sol.multiplier, hist=hist.tolist()))
    return dict(bins=bins.tolist(), seed=SEED, n=REPEATS, rows=rows), plans
