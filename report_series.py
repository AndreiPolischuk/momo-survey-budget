"""Таблицы §§7.2–7.4, эталон §8.1 и данные для четырёх рисунков."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from problem import generate, loss, gradient, BUDGET, GOAL, PENALTY
from method import solve
from experiments import simulate_waves
from run import OUT, table


def reference(A, p):
    """SLSQP выбирает грань независимо от ПГС. Проверяем ККТ на всех координатах."""
    n = A.shape[1]
    u = np.full(n, 1/n)
    raw = minimize(lambda x: loss(A, p, x), u, method="SLSQP",
                   jac=lambda x: gradient(A, p, x), bounds=[(0, None)]*n,
                   constraints={"type": "eq", "fun": lambda x: x.sum()-1,
                                "jac": lambda x: np.ones(n)},
                   options={"ftol": 1e-14, "maxiter": 1000})
    if not raw.success:
        raise RuntimeError(raw.message)
    mask = raw.x > 1e-7
    B = A[:, mask]
    m = B.shape[1]
    H = B.T @ B + PENALTY*np.eye(m)
    e = np.ones((m, 1))
    K = np.block([[H, e], [e.T, np.zeros((1, 1))]])
    sol = np.linalg.solve(K, np.r_[B.T @ p + PENALTY*u[mask], 1.])
    x = np.zeros(n)
    x[mask] = sol[:-1]
    slack = gradient(A, p, x) + sol[-1]
    if (abs(x.sum()-1) > 1e-12 or x.min() < 0 or slack.min() < -1e-12
            or np.max(np.abs(slack[mask])) > 1e-12):
        raise ArithmeticError("Не выполнены условия ККТ")
    return raw, x


def gap(A, p, x):
    g = gradient(A, p, x)
    return float(g @ x - g.min())


def measure(A, p, lam=PENALTY, method="pg", *, record=False, **kwargs):
    # Норму вычисляем один раз до пяти запусков. История — отдельный запуск.
    L = (np.linalg.norm(A, 2)**2 if method == "pg"
         else np.max(np.sum(A*A, axis=0))) + lam
    args = dict(method=method, constant=L, **kwargs)
    times = []
    for _ in range(5):
        start = perf_counter()
        result = solve(A, p, lam, **args)
        times.append(1000*(perf_counter()-start))
    trace = []
    if record:
        def observe(k, x, G):
            trace.append((k, 1000*(perf_counter()-start), loss(A, p, x, lam), G))
        start = perf_counter()
        solve(A, p, lam, observer=observe, **args)
    return result, np.median(times), np.asarray(trace)


def variations(n):
    return [
        ("Шаг 1/L", {}),
        ("Шаг 0,5/L", dict(step_factor=.5)),
        ("Шаг 1,9/L", dict(step_factor=1.9)),
        ("Шаг 20/L", dict(step_factor=20, max_steps=1000, return_at_limit=True)),
        ("Случайный старт", dict(x0=np.random.default_rng(7).dirichlet(np.ones(n)))),
        ("Допуск 10⁻⁵", dict(tol=1e-5)),
    ]


def reproduce():
    from report_figures import draw
    OUT.mkdir(exist_ok=True)
    p, R = generate()
    A = BUDGET*R/GOAL
    raw, ref = reference(A, p)
    fref = loss(A, p, ref)
    table("reference.csv", ["method", "steps", "loss", "gap", "distance_to_ref", "active"],
          [(label, steps, loss(A, p, x), gap(A, p, x), np.linalg.norm(x-ref),
            int((x > 1e-7).sum())) for label, steps, x in
           [("SLSQP", raw.nit, raw.x), ("KKT", "", ref)]])
    table("reference_plan.csv", ["platform", "SLSQP", "KKT"],
          [(f"P{k+1:03}", a, b) for k, (a, b) in enumerate(zip(raw.x, ref))])
    traces, rows, comparison = {}, [], []
    for name, options in variations(A.shape[1]):
        result, ms, trace = measure(A, p, record=True, **options)
        traces[name] = trace
        tol = options.get("tol", 1e-7)
        rows.append((name, tol, result.steps, ms, result.gap, loss(A, p, result.x)-fref,
                     "converged" if result.gap <= tol else "limit"))
        if not options:
            base, base_ms, pg = result, ms, trace
    table("steps.csv", ["variant", "tol", "steps", "ms", "gap", "loss_error", "status"], rows)
    rate = np.exp(np.polyfit(pg[200:451, 0], np.log(pg[200:451, 2]-fref), 1)[0])
    print(f"Множитель убывания, шаги 200–450: {rate:.5f}")
    for budgets, values in [(False, [0, .01, .03, .05, .1, .2, .4, 1.]),
                            (True, [250, 400, 450, 500, 550, 600, 800])]:
        rows = []
        for v in values:
            budget, lam = (v, PENALTY) if budgets else (BUDGET, v)
            res, ms, _ = measure(budget*R/GOAL, p, lam)
            x = res.x
            if lam == 0:
                plain = x
            c = budget*(R @ x)
            rows.append((budget, lam, res.steps, ms, c.sum(), np.mean((c-GOAL*p)**2)**.5,
                         50*np.abs(c/c.sum()-p).sum(), 1/(x@x), 100*x.max(), res.gap))
        table("budget.csv" if budgets else "penalty.csv",
              ["budget_k", "lambda", "steps", "ms", "responses", "rmse", "tv_pct",
               "effective", "max_pct", "gap"], rows)
    kl, kl_ms, mirror = measure(A, p, method="kl", record=True)
    for label, res, ms in [("PG", base, base_ms), ("KL", kl, kl_ms)]:
        comparison.append((label, res.steps, ms, loss(A, p, res.x),
                           np.linalg.norm(res.x-ref), res.gap))
    table("methods.csv", ["method", "steps", "ms", "loss", "distance_to_ref", "gap"], comparison)
    _, large = generate(n=800)
    rows = []
    for n in (50, 100, 200, 400, 800):
        res, ms, _ = measure(BUDGET*large[:, :n]/GOAL, p)
        rows.append((n, res.steps, ms, 1000*ms/res.steps, res.gap))
    table("scale.csv", ["n", "steps", "ms", "us_per_step", "gap"], rows)
    u = np.full(len(base.x), 1/len(base.x))
    _, mse = simulate_waves(p, R, [u, plain, base.x])
    draw(OUT, np.stack([GOAL*p, BUDGET*(R@u), BUDGET*(R@base.x)]),
         traces, pg, mirror, fref, np.sqrt(mse))


if __name__ == "__main__":
    reproduce()
