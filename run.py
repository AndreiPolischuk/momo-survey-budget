"""Запуск из папки с исходниками: python run.py"""
import csv
import json
from pathlib import Path
import numpy as np
from problem import generate, BUDGET, GOAL, GROUPS, report_metrics
from method import solve
from experiments import repeat_report, scenarios, FLOORS

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def table(file, header, rows):
    with (OUT / file).open("w", encoding="utf-8-sig", newline="") as out:
        wr = csv.writer(out, delimiter=";")
        wr.writerow(header)
        wr.writerows(rows)


def integer_rubles(x):
    """Округление основного плана методом наибольших остатков из §9."""
    total = int(1000*BUDGET)
    amounts = x * total
    rubles = np.floor(amounts).astype(int)
    add = total - int(rubles.sum())
    rubles[np.argsort(-(amounts-rubles), kind="stable")[:add]] += 1
    assert rubles.sum() == total
    return rubles


def run():
    OUT.mkdir(exist_ok=True)
    p, R = generate()
    A = BUDGET * R / GOAL
    base = solve(A, p, keep_history=True)
    mirror = solve(A, p, method="kl", keep_history=True)
    plain = solve(A, p, lam=0.)
    equal = np.full(A.shape[1], 1/A.shape[1])
    validation = repeat_report(p, R, [equal, plain.x, base.x])
    extension, plans = scenarios(p, R, base)
    key = dict(equal=report_metrics(R, p, equal), base=report_metrics(R, p, base.x),
               pg_steps=base.steps, mirror_steps=mirror.steps, pg_gap=base.gap,
               mirror_gap=mirror.gap, distance=np.linalg.norm(base.x-mirror.x),
               validation=validation)
    assert (base.steps, mirror.steps) == (495, 85294)
    assert abs(key["base"]["older"]-480.729)<.002
    print(json.dumps(key, ensure_ascii=False, indent=2))
    names = [f"P{i+1:03}" for i in range(A.shape[1])]
    table("rates.csv", ["sex", "age", "education", "target_share", *names],
          [(*g, p[i], *R[i]) for i,g in enumerate(GROUPS)])
    rounded = integer_rubles(base.x)
    table("allocation.csv", ["platform", "rubles", "share", "expected_responses"],
          [(j, int(rounded[k]), base.x[k], BUDGET*base.x[k]*R[:,k].sum()) for k,j in enumerate(names)])
    # Непрерывные доли до округления, по ним рассчитаны таблицы и диаграммы.
    table("scenario_shares.csv", ["platform", "base", *[f"min_{f}" for f in FLOORS[1:]]],
          [(j, *[x[k] for x in plans]) for k, j in enumerate(names)])
    table("groups.csv", ["sex", "age", "education", "target", "equal", "base",
                          *[f"min_{f}" for f in FLOORS[1:]]],
          [(*g, GOAL*p[i], *[BUDGET*(R[i] @ x) for x in [equal, *plans]]) for i,g in enumerate(GROUPS)])
    # Разреженная запись истории на логарифмической сетке, включая последний шаг.
    lines = []
    for name, result in [("projection", base), ("KL", mirror)]:
        k = np.unique(np.r_[0, np.round(np.geomspace(1, result.steps, 700)).astype(int)])
        lines.extend((name, int(i), result.history[i]) for i in k)
    table("convergence.csv", ["method", "iteration", "gap"], lines)
    fields = [k for k in extension["rows"][0] if k != "hist"]
    table("scenarios.csv", fields, [[row[k] for k in fields] for row in extension["rows"]])
    for row in extension["rows"]:
        print(f"Прогноз {row['older']:7.2f}, минимум 500 получен в "
              f"{row['hits']:5}/{row['n']} опытах ({row['hit_pct']:.2f}%). "
              f"Перенос {row['moved']:.2f} руб., RMSE {row['rmse']:.3f}.")
    (OUT / "report_check.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    (OUT / "extension.json").write_text(json.dumps(extension, indent=2), encoding="utf-8")
    template = HERE / "template.html"
    if template.is_file():
        html = template.read_text(encoding="utf-8").replace("__SIMULATION_DATA__",
                                                          json.dumps(extension, allow_nan=False))
        (OUT / "quota.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    run()
    from report_series import reproduce
    reproduce()
