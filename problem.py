"""Данные и функция потерь из §2 и §7.1 Survey_Report.pdf."""
import numpy as np

BUDGET = 500.0  # тыс. руб.
GOAL = 2000
PENALTY = 0.05
COST_PILOT = 5.0
AGE = ("18–29", "30–44", "45–59", "60+")
EDUCATION = ("Общее", "Среднее профессиональное", "Высшее")
GROUPS = [(sex, age, edu) for sex in ("М", "Ж") for age in AGE for edu in EDUCATION]
SENIOR = np.array([age == "60+" for _, age, _ in GROUPS])


def generate(seed=42, n=100, *, online_bias=True):
    """Вернуть целевые доли p и прогноз R в анкетах на тысячу рублей."""
    age = np.array([0.19, 0.29, 0.27, 0.25])
    women = np.array([0.49, 0.51, 0.54, 0.60])
    education = np.array([[.33, .35, .32], [.15, .39, .46],
                          [.18, .44, .38], [.29, .43, .28]])
    sex = np.stack([1 - women, women])
    cells = (age * sex)[:, :, None] * education
    p = cells.ravel()
    age_weights = np.array([1.60, 1.22, .86, .54])
    edu_weights = np.array([.82, 1., 1.23])
    w = (cells * age_weights[None, :, None] * edu_weights).ravel()
    w /= w.sum()
    if not online_bias:
        # Сценарий проверки. Отключаем и возрастные, и образовательные коэффициенты.
        w = p.copy()
    rng = np.random.default_rng(seed)
    rates = np.empty((len(p), n))
    for j in range(n):
        group = rng.choice(len(p), p=.65*w + .35*p)
        alpha = rng.uniform(.18, .48)
        profile = (1-alpha) * rng.dirichlet(45*w)
        profile[group] += alpha
        rates[:, j] = rng.uniform(2.8, 5.6) * profile
    return p, rates


def loss(A, p, x, lam=PENALTY):
    err = A @ x - p
    shift = x - 1 / len(x)
    return (err @ err + lam * (shift @ shift)) / 2


def gradient(A, p, x, lam=PENALTY):
    return A.T @ (A @ x - p) + lam * (x - 1 / len(x))


def report_metrics(R, p, x):
    c = BUDGET * (R @ x)
    return dict(total=c.sum(), older=c[SENIOR].sum(),
                rmse=np.mean((c-GOAL*p)**2)**.5,
                tv=50*np.abs(c/c.sum()-p).sum(),
                effective=1/(x@x), active=int((x>1e-12).sum()))
