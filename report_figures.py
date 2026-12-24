"""Рисунки 1–4 отчёта. Работает без графического интерфейса."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from problem import AGE

COLORS = ["#174879", "#cc5a16", "#008474", "#9d3e6e", "#6855ad", "#71521c"]


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def convergence(path, title, traces, fref, log_x):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex="col", sharey="row")
    fig.subplots_adjust(hspace=.14, wspace=.1, top=.81, bottom=.11)
    fig.suptitle(title, fontsize=16, weight="bold", y=.98)
    for i, (name, data) in enumerate(traces.items()):
        k, ms, f, gap = data.T
        for col, x in enumerate((k+int(log_x), ms+.01*int(log_x))):
            for row, y in enumerate((f-fref, gap)):
                ax = axes[row, col]
                ax.plot(x, y, label=name, color=COLORS[i], lw=1.6,
                        ls="--" if i == 5 else "-")
                ax.scatter(x[-1], y[-1], color=COLORS[i], s=18, zorder=4)
    for ax in axes.flat:
        ax.set_yscale("log")
        if log_x:
            ax.set_xscale("log")
    for ax in axes[1]:
        ax.axhline(1e-7, ls=":", lw=1, color="#263343")
    axes[0, 0].set_ylabel("Ошибка по цели  $f - f_{ref}$")
    axes[1, 0].set_ylabel("Зазор G")
    axes[1, 0].set_xlabel("Итерация k + 1" if log_x else "Итерация k")
    axes[1, 1].set_xlabel("Время + 0,01 мс" if log_x else "Время, мс")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .94), ncol=3, frameon=False)
    save(fig, path)


def draw(out, counts, traces, pg, mirror, fref, errors):
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#aab7bf", "axes.axisbelow": True,
                         "axes.grid": True, "grid.color": "#e1e8ed",
                         "font.size": 10, "text.color": "#162f48"}):
        fig, ax = plt.subplots(figsize=(9, 4.3))
        by_age = counts.reshape(3, 2, 4, 3).sum(axis=(1, 3))
        for i, label in enumerate(["План", "Поровну", "После оптимизации"]):
            bars = ax.bar(np.arange(4)+(i-1)*.25, by_age[i], .23, color=COLORS[i], label=label)
            ax.bar_label(bars, fmt="%.0f", padding=3)
        ax.set(xticks=range(4), xticklabels=AGE, ylabel="Число анкет", xlabel="Возраст, лет",
               ylim=(0, 860))
        ax.set_title("Ожидаемый набор по возрасту", weight="bold", fontsize=15, pad=12)
        ax.xaxis.grid(False)
        ax.legend(ncol=3, frameon=False)
        save(fig, out/"fig1_age.png")
        convergence(out/"fig2_steps.png", "Влияние шага, старта и допуска на сходимость ПГС",
                    traces, fref, False)
        convergence(out/"fig3_methods.png", "Сходимость двух методов",
                    {"Проекционный спуск": pg, "Зеркальный спуск с KL": mirror}, fref, True)
        fig, ax = plt.subplots(figsize=(9, 4.3))
        bins = np.arange(0, max(62, errors.max()+2), 2)
        for i, label in enumerate(["Поровну", "Без штрафа", "Со штрафом"]):
            h, _ = np.histogram(errors[:, i], bins=bins)
            ax.stairs(h, bins, color=COLORS[i], lw=2, label=label)
            ax.stairs(h, bins, color=COLORS[i], fill=True, alpha=.12)
        ax.set(xlabel="RMSE по 24 группам в одной волне, анкет", ylabel="Число волн",
               xlim=(0, bins[-1]))
        ax.set_title("Ошибки квот в 1 000 модельных опросах", weight="bold", fontsize=15, pad=12)
        ax.legend(frameon=False)
        save(fig, out/"fig4_waves.png")
