"""Сопряжённые градиенты на гранях симплекса. Запуск python cg.py."""
import csv
from pathlib import Path
import numpy as np
from problem import generate, gradient, loss, report_metrics, BUDGET, GOAL, PENALTY
from method import solve


def simplex_cg(A, p, tol=1e-7, limit=5000):
    n = A.shape[1]
    x = np.full(n, 1/n)
    free = np.ones(n, dtype=bool)
    direction = None
    trace = []
    for k in range(limit+1):
        g = gradient(A, p, x)
        gap = float(g @ x - g.min())
        trace.append((k, gap, loss(A, p, x), int((x > 0).sum())))
        if gap <= tol:
            return x, trace
        # Минус градиент в касательном пространстве текущей грани.
        r = np.where(free, g[free].mean()-g, 0.)
        if np.linalg.norm(r) < tol/4:
            # На грани достигнута стационарность, но нарушено условие ККТ вне неё.
            free[g.argmin()] = True
            r = np.where(free, g[free].mean()-g, 0.)
            direction = None
        rr = r @ r
        direction = r if direction is None else r + (rr/prev)*direction
        prev = rr
        v = A @ direction
        alpha = rr / (v @ v + PENALTY*(direction @ direction))
        indices = np.flatnonzero(direction < 0)
        ratios = -x[indices]/direction[indices]
        bound = ratios.min()
        x += min(alpha, bound)*direction
        if bound <= alpha:
            hit = indices[ratios == bound]
            x[hit] = 0.
            free[hit] = False
            direction = None
        x = np.maximum(x, 0.)
        x /= x.sum()
    raise RuntimeError("Превышено число шагов")


def main():
    p, R = generate()
    A = BUDGET*R/GOAL
    H = A.T @ A + PENALTY*np.eye(A.shape[1])
    print("AAᵀ", np.linalg.eigvalsh(A @ A.T)[[0,-1]], "H", np.linalg.eigvalsh(H)[[0,-1]])
    u = np.full(A.shape[1], 1/A.shape[1])
    y = np.linalg.solve(H, A.T @ p + PENALTY*u)
    z = np.linalg.solve(H, np.ones_like(u))
    y -= z*((y.sum()-1)/z.sum())
    print("Только равенство", y.min(), (y<0).sum())
    x, trace = simplex_cg(A,p)
    print(trace[:4], trace[-1], report_metrics(R,p,x))
    for method in ('pg','kl'):
        res = solve(A,p,method=method)
        print(method,res.steps,res.gap,loss(A,p,res.x),np.linalg.norm(res.x-x))
    out = Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    for name, header, rows in [('cg_trace', ('step','gap','loss','positive'), trace),
                               ('cg_plan', ('platform','share'), [(f'P{i:03}',a) for i,a in enumerate(x,1)])]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == '__main__':
    main()
