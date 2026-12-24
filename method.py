"""Проекция на симплекс, зеркальный спуск и дополнительное ограничение на прогноз."""
from dataclasses import dataclass
import numpy as np
from problem import gradient, PENALTY, GOAL, SENIOR


@dataclass
class Solution:
    x: np.ndarray
    steps: int
    gap: float
    history: list
    multiplier: float = 0.


def project(v):
    """Евклидова проекция, раздел 4.1 отчёта."""
    z = np.sort(v)[::-1]
    # Последний индекс с z > t определяет порог для положительных долей.
    t = (np.cumsum(z)-1) / np.arange(1, len(z)+1)
    return np.maximum(v - t[np.flatnonzero(z > t)[-1]], 0.)


def solve(A, p, lam=PENALTY, *, method="pg", tol=1e-7, reward=None,
          x0=None, keep_history=False, max_steps=100_000, step_factor=1.,
          observer=None, return_at_limit=False, constant=None):
    """Минимизировать f(x) − rewardᵀx. Остановка по зазору Франка – Вульфа."""
    if method not in ("pg", "kl"):
        raise ValueError("Ожидается pg или kl")
    n = A.shape[1]
    x = np.full(n, 1/n) if x0 is None else np.array(x0, dtype=float, copy=True)
    if np.min(x)<0 or not np.isclose(x.sum(), 1):
        raise ValueError("Начальные доли должны принадлежать симплексу")
    if method == "kl":
        if np.min(x)<=0:
            raise ValueError("Для KL нужны положительные начальные доли")
        logx = np.log(x)
    if constant is not None:
        const = constant
    elif method == "kl":
        const = np.max(np.sum(A*A, axis=0)) + lam
    else:
        const = np.linalg.norm(A, 2)**2 + lam
    step = step_factor / const
    history = []
    for k in range(max_steps + 1):
        g = gradient(A, p, x, lam)
        if reward is not None:
            g -= reward
        gap = float(g @ x - g.min())
        if observer is not None:
            observer(k, x, gap)
        if keep_history:
            history.append(gap)
        if gap <= tol:
            return Solution(x, k, gap, history)
        if k == max_steps:
            if return_at_limit:
                return Solution(x, k, gap, history)
            break
        if method == "pg":
            x = project(x - step*g)
        else:
            logx -= step*g
            # Общий сдвиг сохраняет нормированные доли и исключает переполнение exp.
            logx -= logx.max()
            x = np.exp(logx)
            x /= x.sum()
    raise RuntimeError(f"Достигнут предел {max_steps} шагов, зазор {gap:.4g}")


def with_floor(A, p, minimum, base=None):
    """Требовать E[число анкет 60+] >= minimum при прежнем бюджете.

    Сумма строк для группы 60+ даёт a. Для множителя t >= 0 решаем
    min f(x) - t aᵀx на том же симплексе. При росте t величина aᵀx(t)
    не убывает. Подбираем t делением отрезка пополам с допустимой правой
    границей. Число анкет равно GOAL * aᵀx(t).
    """
    base = base if base is not None else solve(A, p)
    a = A[SENIOR].sum(axis=0)
    target = minimum / GOAL
    if target > a.max():
        raise ValueError("Недостижимая квота при этом бюджете")
    if a @ base.x >= target:
        return base
    lo, hi = 0., 0.01
    def inner(t, x0):
        res = solve(A, p, tol=1e-11, reward=t*a, x0=x0)
        res.multiplier = t
        return res
    upper = inner(hi, base.x)
    while a @ upper.x < target:
        hi *= 2
        upper = inner(hi, upper.x)
    start = upper.x
    for _ in range(45):
        if 0 <= GOAL*(a @ upper.x - target) < 1e-6:
            break
        mid = (lo+hi)/2
        trial = inner(mid, start)
        start = trial.x
        if a @ trial.x >= target:
            hi, upper = mid, trial
        else:
            lo = mid
    if GOAL * (a @ upper.x - target) > 1e-4:
        raise RuntimeError("Не удалось подобрать множитель с нужной точностью")
    return upper
