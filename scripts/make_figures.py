"""Draw Figures 3 to 10 from the solutions in data/, and write the plotted thresholds to
results/thresholds.csv.

Usage: python scripts/make_figures.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matplotlib.lines import Line2D

from oe.cases import LATER_TIMES, ORDER_SIZES, PARAMETER_SETS, TRANSIENT_TIMES
from oe.model import Params
from oe.plotting import (BOTTOM, CELL_H, CELL_W, HEIGHT, KAPPA_MINUS, KAPPA_PLUS, MU_LABEL, PAIR, contour, format_imbalance_axis,
                         name_regions, panels, save, set_style, two_sided)
from oe.solution import RESULTS, Solution, load_order_sizes

KAPPA = np.linspace(0.05, 10, 241)                       # grid of the panels in the intensities
MINUS, PLUS = np.meshgrid(KAPPA, KAPPA)
INVENTORY, MU = np.linspace(0.05, 5, 121), np.linspace(0, 1, 401)
X, M = np.meshgrid(INVENTORY, MU)
TOTAL = 6.0                                              # kappa_plus + kappa_minus in the plots against the imbalance
IMBALANCE = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
STATES = [(5, 1), (3, 3), (1, 5)]                        # (kappa_plus, kappa_minus) in Figures 4 and 7
MARKERS = ["o", "s", "^"]


def pair(kp, km):
    return f"{PAIR[:-1]}=({kp:g},{km:g})$"


def threshold_curves(sol, d=5.0):
    """Thresholds at the imbalances IMBALANCE and -IMBALANCE."""
    half = IMBALANCE/2
    below = np.array([sol.threshold(TOTAL/2 + h, TOTAL/2 - h, d) for h in half])
    above = np.array([sol.threshold(TOTAL/2 - h, TOTAL/2 + h, d) for h in half])
    return below, above


def exercise_region_intensities(sol):
    """Figure 3: gain x U of the optimal strategy over an immediate liquidation, for x = 5 and d = 1."""
    fig, axes = panels(1, 3)
    for ax, mu in zip(axes[0], (0.9, 0.5, 0.1)):
        contour(fig, ax, KAPPA, KAPPA, 5.0*sol(PLUS, MINUS, mu, 1.0), rf"$\mu={mu:g}$", KAPPA_MINUS, KAPPA_PLUS)
    save(fig, "exercise_region_intensities")


def exercise_region_filter_inventory(sol):
    """Figure 4: the same gain against the inventory and the filter, for d = 5. The central panel has the scale of the others."""
    gains = [X*sol(kp, km, M, 5.0) for kp, km in STATES]
    top = max(gains[0].max(), gains[2].max())
    fig, axes = panels(1, 3)
    for i, (ax, state, gain) in enumerate(zip(axes[0], STATES, gains)):
        contour(fig, ax, INVENTORY, MU, gain, pair(*state), "Inventory", "Filter probability", top if i == 1 else None)
    save(fig, "exercise_region_filter_inventory")


def thresholds(sol):
    """Figure 5: liquidation threshold against the imbalance, the deviation and the time."""
    fig, axes = panels(1, 3)
    for i, d in enumerate((0.0, 5.0, 10.0)):
        two_sided(axes[0, 0], IMBALANCE, *threshold_curves(sol, d), color=f"C{i}", marker=MARKERS[i], ms=4, label=f"$d={d:g}$")
    format_imbalance_axis(axes[0, 0], r"$t=0$")
    axes[0, 0].legend(loc="upper right", fontsize=10)

    deviations = np.linspace(-5, 12.5, 8)
    for i, (kp, km) in enumerate(((5, 1), (4, 2), (3.5, 2.5))):
        style = dict(color=f"C{i}", marker=MARKERS[i], ms=4, label=f"$({kp:g},{km:g})$")
        axes[0, 1].plot(deviations, [sol.threshold(kp, km, d) for d in deviations], **style)
        later = [sol.later_threshold(kp - km, kp + km, t, 5.0) for t in LATER_TIMES]
        axes[0, 2].plot([0.0] + LATER_TIMES, [sol.threshold(kp, km, 5.0)] + later, **style)
    axes[0, 1].set(xlabel=r"Price deviation $d$", title=r"$t=0$")
    axes[0, 2].set(xlabel=r"Time $t$", title=r"$d=5$")
    for ax in axes[0, 1:]:
        ax.set(ylabel=MU_LABEL, ylim=(0, 1.02))
        ax.grid(alpha=0.4)
        ax.legend(title=PAIR, loc="upper left")
    name_regions(axes[0, 1], [("wait", 8.5, 0.86), ("sell", 3.75, 0.07)])
    name_regions(axes[0, 2], [("wait", 2.6, 0.75), ("sell", 1.75, 0.08)])
    save(fig, "appendix_thresholds")


def market_impact():
    """Figure 6: impact function Q of Table 1, for c = 0.7 and c = 1."""
    fig, axes = panels(1, 1)
    ax, v = axes[0, 0], np.linspace(0, 5, 501)
    for c in (0.7, 1.0):
        ax.plot(v, Params(c=c).Q(v), ls="--", lw=1.8, label=f"$c={c:g}$")
    ax.set(xlabel="Order size", ylabel="Market impact")
    ax.grid(alpha=0.4)
    ax.legend(loc="lower right")
    save(fig, "market_impact")


def order_sizes():
    """Figure 7: size of the first trade at t = 0, for the parameters of ORDER_SIZES. It is zero where the agent waits."""
    fig, axes = panels(2, 3)
    x = np.linspace(1, ORDER_SIZES.inventory[-1], 100)
    for row, c in zip(axes, ORDER_SIZES.params):
        for ax, (kp, km) in zip(row, STATES):
            size = load_order_sizes(c, abs(kp - km)).order_size(x, MU, ORDER_SIZES.d)
            if kp < km:                                                     # exchange of the regimes
                size = size[::-1]
            contour(fig, ax, x, MU, size, pair(kp, km) + rf", $c={c:g}$", "Inventory", "Filter probability", x[-1])
    save(fig, "order_sizes")


def boundary(ax, sol, color, ls, lw):
    """Boundary of the exercise region in the intensities, for mu = 0.9 and d = 1."""
    ax.contour(KAPPA, KAPPA, sol.liquidation_margin(PLUS, MINUS, 0.9, 1.0), levels=[0.0], colors=[color], linestyles=[ls],
               linewidths=lw)


def parameter_sets(sols):
    """Figure 8: the parameter sets of Table 3."""
    styles = {
        "table1": ("k", "-", 2.2, "Table 1"), "c_0.7": ("C0", "--", 1.4, "$c=0.7$"),
        "eta_0.5": ("C1", ":", 1.6, r"$\eta=0.5$"), "c0_0.5": ("C2", "-.", 1.4, "$c_0=0.5$"),
        "beta_1": ("C3", "-", 1.4, r"$\beta=1$"), "nu_0.5": ("C4", "-", 1.4, r"$\nu=0.5$"),
        "nu_0.2_rho_1": ("C5", "-", 1.4, r"$\nu=0.2,\ \rho=1$")}
    fig, axes = panels(1, 2, extra_width=2.0)
    for name, (color, ls, lw, _) in styles.items():
        boundary(axes[0, 0], sols[name], color, ls, lw)
        two_sided(axes[0, 1], IMBALANCE, *threshold_curves(sols[name]), color=color, ls=ls, lw=lw, marker="o", ms=3)
    axes[0, 0].set(xlabel=KAPPA_MINUS, ylabel=KAPPA_PLUS, title=r"Exercise boundary, $\mu=0.9$")
    name_regions(axes[0, 0], [("wait", 2.7, 7.5), ("sell", 4.6, 0.65)])
    name_regions(axes[0, 0], [("wait", 9.35, 0.4)], fontsize=10)
    format_imbalance_axis(axes[0, 1], r"Threshold, $d=5$, $t=0$")
    width = 2*CELL_W + 2.0
    fig.legend([Line2D([0], [0], color=c, ls=ls, lw=lw) for c, ls, lw, _ in styles.values()], [s[3] for s in styles.values()],
               loc="center left", bbox_to_anchor=((2*CELL_W - 0.55)/width, (BOTTOM + 0.5*HEIGHT)/CELL_H))
    save(fig, "appendix_parameters")


def transition_rates(sols):
    """Figure 9: equal and unequal transition rates."""
    equal = {"rates_0_0": ("0", "C0", "--", 1.5, "s"), "rates_0.2_0.2": ("0.2", "k", "-", 2.2, "o"),
             "rates_0.5_0.5": ("0.5", "C1", "-.", 1.5, "^"), "rates_1_1": ("1", "C3", "-", 1.5, "D")}
    unequal = {"rates_0.2_0.2": (r"$(0.2,\,0.2)$", "k", "-", 2.2, "o"), "rates_0.1_0.3": (r"$(0.1,\,0.3)$", "C2", "--", 1.5, "s"),
               "rates_0.3_0.1": (r"$(0.3,\,0.1)$", "C4", "-.", 1.5, "^")}
    fig, axes = panels(1, 3)
    for name, (_, color, ls, lw, _) in equal.items():
        boundary(axes[0, 0], sols[name], color, ls, lw)
    axes[0, 0].set(xlabel=KAPPA_MINUS, ylabel=KAPPA_PLUS, title=r"Exercise boundary, $\mu=0.9$")
    name_regions(axes[0, 0], [("wait", 2.7, 7.5), ("sell", 6.0, 3.6)])
    name_regions(axes[0, 0], [("wait", 9.42, 0.3)], fontsize=9)
    for ax, group, title, legend in ((axes[0, 1], equal, "Threshold, equal rates", r"$\psi_{12}=\psi_{21}$"),
                                     (axes[0, 2], unequal, "Threshold, unequal rates", r"$(\psi_{12},\psi_{21})$")):
        for name, (label, color, ls, lw, marker) in group.items():
            two_sided(ax, IMBALANCE, *threshold_curves(sols[name]), color=color, ls=ls, lw=lw, marker=marker, ms=3.5, label=label)
        format_imbalance_axis(ax, title)
        ax.legend(title=legend, loc="upper right", fontsize=10, title_fontsize=10, framealpha=1, borderpad=0.3, labelspacing=0.25)
    save(fig, "appendix_transition_rates")


def transient_impact_times():
    """Figure 10: nu = 0.2 and rho = 1 at several times."""
    styles = [("#d9b3a6", "-", "o"), ("#bd8272", "-", "s"), ("#8c564b", "-", "^"), ("#5a332b", "--", "D"), ("k", ":", "v")]
    fig, axes = panels(1, 2, extra_width=1.3)
    lines = []
    for name, (color, ls, marker) in zip(TRANSIENT_TIMES.values(), styles):
        sol, style = Solution(name), dict(color=color, ls=ls, lw=1.8, marker=marker, ms=4)
        boundary(axes[0, 0], sol, color, ls, 2.0)
        two_sided(axes[0, 1], IMBALANCE, *threshold_curves(sol), **style)
        lines.append(Line2D([0], [0], **style))
    axes[0, 0].set(xlabel=KAPPA_MINUS, ylabel=KAPPA_PLUS, title=r"Exercise boundary, $\mu=0.9$")
    name_regions(axes[0, 0], [("wait", 3.0, 7.8), ("sell", 7.6, 1.3)])
    format_imbalance_axis(axes[0, 1], r"Threshold, $d=5$",
                          [("sell", -3.5, 0.93), ("wait", -3.9, 0.13), ("wait", 3.9, 0.86), ("sell", 3.5, 0.07)])
    width = 2*CELL_W + 1.3
    fig.legend(lines, [f"$t={t:g}$" for t in TRANSIENT_TIMES], loc="center left",
               bbox_to_anchor=((2*CELL_W - 0.55)/width, (BOTTOM + 0.5*HEIGHT)/CELL_H))
    save(fig, "appendix_parameters_nu02_times", bbox_inches="tight")


def write_thresholds(sols):
    """Thresholds of Figures 8 and 9 (t = 0, d = 5, total intensity 6)."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS/"thresholds.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "imbalance", "threshold"])
        for name, sol in sols.items():
            below, above = threshold_curves(sol)
            points = list(zip(-IMBALANCE[::-1], above[::-1])) + list(zip(IMBALANCE, below))
            writer.writerows([name, f"{imb:g}", f"{value:.4f}"] for imb, value in points)


if __name__ == "__main__":
    set_style()
    names = [*PARAMETER_SETS, "rates_0_0", "rates_0.2_0.2", "rates_0.5_0.5", "rates_1_1", "rates_0.1_0.3", "rates_0.3_0.1"]
    solutions = {name: Solution(name) for name in names}
    exercise_region_intensities(solutions["table1"])
    exercise_region_filter_inventory(solutions["table1"])
    thresholds(solutions["table1"])
    market_impact()
    order_sizes()
    parameter_sets(solutions)
    transition_rates(solutions)
    transient_impact_times()
    write_thresholds(solutions)
