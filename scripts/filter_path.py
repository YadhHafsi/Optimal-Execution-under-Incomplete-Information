"""Draw Figure 2: one simulated path of the hidden regime, of the order flow and of the filter.

The path starts from regime 1 with (kappa_plus, kappa_minus) = (60, 1) and a prior probability of 1/2, with the parameters
of Table 1. The orders are simulated exactly, by thinning. The seed is the first one for which the regime changes exactly
once between t = 1 and t = 2.5, so that the figure shows a change of regime away from the ends of the horizon.

Usage: python scripts/filter_path.py [--pgf]      (--pgf also writes the PGF files included in the LaTeX source)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oe.plotting as plotting
from oe.model import Params
from oe.solution import FIGURES

plt = plotting.plt
SEED, KAPPA_PLUS, KAPPA_MINUS, PRIOR = 16, 60.0, 1.0, 0.5


def relax(value, limit, rate, duration):
    return limit + (value - limit)*np.exp(-rate*duration)


def simulate(par, seed):
    """Times of the changes of regime, and array of orders (time, side, filter after the order)."""
    rng = np.random.default_rng(seed)
    switches, t = [], rng.exponential(1/par.psi12)
    while t < par.T:                                      # equal rates in the two regimes
        switches.append(t)
        t += rng.exponential(1/par.psi12)
    kp, km, mu, t, orders = KAPPA_PLUS, KAPPA_MINUS, PRIOR, 0.0, []
    while True:
        rate = max(kp + km, 2*par.lam_inf)                # bound of the total intensity until the next order
        wait = rng.exponential(1/rate)
        t += wait
        if t >= par.T:
            return np.array(switches), np.array(orders)
        kp, km = (relax(k, par.lam_inf, par.beta, wait) for k in (kp, km))
        mu = relax(mu, par.mu_bar, par.switch_rate, wait)
        if rng.uniform() > (kp + km)/rate:
            continue
        in_regime_1 = np.searchsorted(switches, t, side="right") % 2 == 0
        buy = rng.uniform() < (kp if in_regime_1 else km)/(kp + km)
        kick = par.kick(rng.exponential(1/par.zeta))
        likelihood = (kp, km) if buy else (km, kp)        # intensity of the observed side in regimes 1 and 2
        mu = mu*likelihood[0]/(mu*likelihood[0] + (1 - mu)*likelihood[1])
        orders.append((t, 1 if buy else -1, mu))
        kp, km = kp + kick, km + kick


def filter_curve(par, orders):
    """Filter on a fine time grid: relaxation between two orders, jump at each order."""
    times, values, t0, mu0 = [0.0], [PRIOR], 0.0, PRIOR
    for t, _, mu in [*orders, (par.T, 0, np.nan)]:
        grid = np.linspace(t0, t, 4)[1:]
        times += [*grid, t]
        values += [*relax(mu0, par.mu_bar, par.switch_rate, grid - t0), mu]
        t0, mu0 = t, mu
    return np.array(times[:-1]), np.array(values[:-1])


def draw_filter(times, mu, T):
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.plot(times, mu, color="C0", lw=1.0, label=r"$\pi_t(1)$")
    ax.plot(times, 1 - mu, color="C1", lw=1.0, label=r"$\pi_t(2)$")
    ax.set(xlabel="Time", ylabel="Probability", xlim=(-0.15, T + 0.15), ylim=(-0.05, 1.05))
    ax.grid(True)
    ax.legend(loc="center", bbox_to_anchor=(0.25, 0.5), fontsize=8)
    fig.tight_layout()
    return fig


def draw_orders(times, mu, switches, orders, T):
    fig, ax = plt.subplots(figsize=(7, 3.9))
    state = ax.twinx()
    counts = []
    for side, color, label in ((1, "k", r"$N_t^+$"), (-1, "g", r"$N_t^-$")):
        arrivals = orders[orders[:, 1] == side, 0]
        n = len(arrivals)
        counts += ax.step([0, *arrivals, T], [*range(n + 1), n], where="post", color=color, lw=1.2, label=label)
    regime = 1 + np.searchsorted(switches, times, side="right") % 2
    states = state.step(times, regime, where="post", color="C0", lw=1.0, label=r"$I_t$")
    states += state.step(times, np.where(mu >= 0.5, 1, 2), where="post", color="C1", lw=1.0, ls="--", label=r"$\hat{I}_t$")
    ax.set(xlabel="Time", ylabel="Counting Process", xlim=(-0.15, T + 0.15))
    ax.grid(True)
    state.set(ylabel="State", yticks=[1, 2], ylim=(0.95, 2.05))
    state.add_artist(state.legend(handles=states, loc="upper left", fontsize=8))
    state.legend(handles=counts, loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pgf", action="store_true", help="also write figures/<name>.pgf (needs LaTeX)")
    args = parser.parse_args()
    parameters = Params()
    switches, orders = simulate(parameters, SEED)
    times, mu = filter_curve(parameters, orders)
    print(f"change of regime at t = {', '.join(f'{s:.3f}' for s in switches)}; "
          f"{(orders[:, 1] > 0).sum()} buy and {(orders[:, 1] < 0).sum()} sell orders")
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "pdf.fonttype": 42})
    for name, fig in (("filter_traj", draw_filter(times, mu, parameters.T)),
                      ("filter_estimate", draw_orders(times, mu, switches, orders, parameters.T))):
        if args.pgf:
            FIGURES.mkdir(exist_ok=True)
            fig.savefig(FIGURES/f"{name}.pgf", backend="pgf")
        plotting.save(fig, name)
