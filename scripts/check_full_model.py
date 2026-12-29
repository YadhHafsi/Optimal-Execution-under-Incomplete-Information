"""Simulate the computed strategy in the original problem and in the reduced problem (Section 6.2, paragraph "Accuracy").

The reduced problem neglects what depends on the price level: bankruptcy, the price floor of the trades (Definition 4.1),
the positive part in the reward (11) of a trade, and the possibility to abandon the inventory at the terminal time. The
same paths are used in the two problems, for several initial prices.

In both problems, the agent follows the rule of the reduced problem: liquidate when U = 0. In the original problem, if the
full liquidation violates the price floor, the agent sells the largest admissible quantity, provided its reward is
positive, and keeps following the rule with the remaining inventory.

Usage: python scripts/check_full_model.py      (about 2 GB of memory; writes results/full_model.csv)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oe.model import Params
from oe.solution import RESULTS
from oe.solver import Grid, interpolate, locate, solve

STATES = [(6.0, 3.0, 0.9, 1.0), (5.0, 1.0, 0.5, 5.0)]    # (kappa_plus, kappa_minus, mu, d) at t = 0
PRICES = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0]            # initial prices P_0 = s + d
INVENTORY, FLOOR, N_PATHS, SEED = 5.0, 0.01, 200000, 1


def reward(par, p, x):
    """C(p, x) with the positive part: only the quantity available at positive prices is paid."""
    p = np.asarray(p, float)
    partial = par.c*np.maximum(p, 0.0)**(par.e + 1)/(par.e*(par.e + 1)) - par.c0
    return np.where(x > 0, np.where(par.Q(x) <= p, par.C(p, x), partial), 0.0)


def nearest(nodes, x):
    i = np.clip(np.searchsorted(nodes, x), 1, len(nodes) - 1)
    return np.where(x - nodes[i - 1] < nodes[i] - x, i - 1, i)


class Rule:
    """Liquidation rule of the reduced problem, read at the nearest node of the grid."""

    def __init__(self, par, region):
        self.par, self.region = par, region

    def __call__(self, n, t, total, mu, d):
        r = self.region
        z = d*np.exp(self.par.rho*t) if r.z_is_scaled else d
        q = (mu - self.par.mu_bar)*np.exp(self.par.switch_rate*t)
        i_q, i_z = (np.clip(np.rint((v - g[0])/(g[1] - g[0])).astype(int), 0, len(g) - 1) for v, g in ((q, r.q), (z, r.z)))
        return r.stop[n, nearest(r.total, total), i_q, i_z]


class Original:
    """Paths of the original problem for one initial price."""

    def __init__(self, par, price, d, n):
        self.par, self.s = par, price - d
        self.d, self.own_impact = np.full(n, d), np.zeros(n)
        self.x, self.paid = np.full(n, INVENTORY), np.zeros(n)
        self.done, self.bankrupt = np.zeros(n, bool), np.zeros(n, bool)

    def price(self, flow):
        return self.s + flow + self.own_impact + self.d

    def trade(self, n, t, total, mu, flow, rule):
        par, p = self.par, self.price(flow)
        ruined = ~self.done & (p <= 0.0)
        self.bankrupt |= ruined
        self.done |= ruined
        wants = ~self.done & rule(n, t, total, mu, self.d)
        allowed = par.Q(self.x) <= p - FLOOR

        block = wants & allowed & (par.C(p, self.x) > 0)
        self.paid[block] += par.C(p, self.x)[block]
        self.x[block] = 0.0
        self.done |= block

        room = np.maximum(p - FLOOR, 0.0)                                   # Q(xi) for the largest admissible trade xi
        xi = par.c*room**par.e/par.e
        partial = wants & ~allowed & (par.C(p, xi) > 0)
        self.paid[partial] += par.C(p, xi)[partial]
        self.x[partial] -= xi[partial]
        self.own_impact[partial] -= par.nu*room[partial]
        self.d[partial] -= (1 - par.nu)*room[partial]

    def total_reward(self, flow):
        """Adds the terminal reward max(C, 0): the remaining inventory is sold or abandoned."""
        return self.paid + np.where(self.done, 0.0, np.maximum(reward(self.par, self.price(flow), self.x), 0.0))


def simulate(par, dt, state, rule):
    """Gain P_tau - P_0 per share in the reduced problem, reward in the original one for each price of PRICES."""
    kp0, km0, mu0, d0 = state
    rng = np.random.default_rng(SEED)
    total, mu = np.full(N_PATHS, kp0 + km0), np.full(N_PATHS, mu0)
    regime_1 = rng.random(N_PATHS) < mu0
    flow, d = np.zeros(N_PATHS), np.full(N_PATHS, d0)                       # permanent impact of the orders, and deviation
    done, gain = np.zeros(N_PATHS, bool), np.zeros(N_PATHS)
    originals = [Original(par, price, d0, N_PATHS) for price in PRICES]
    p_switch = 0.5*(1 - np.exp(-par.switch_rate*dt))                        # equal transition rates

    for n in range(int(round(par.T/dt))):
        t = n*dt
        stop = ~done & rule(n, t, total, mu, d)
        gain[stop] = flow[stop] + d[stop] - d0
        done |= stop
        for original in originals:
            original.trade(n, t, total, mu, flow, rule)

        imb = (kp0 - km0)*np.exp(-par.beta*t)
        kp, km = 0.5*(total + imb), np.maximum(0.5*(total - imb), 1e-4)
        order = rng.random(N_PATHS) < total*dt
        buy = rng.random(N_PATHS) < np.where(regime_1, kp, km)/(kp + km)
        volume = rng.exponential(1/par.zeta, N_PATHS)
        lam_buy = mu*kp + (1 - mu)*km
        mu = np.where(order, np.where(buy, mu*kp/lam_buy, mu*km/(kp + km - lam_buy)), mu)
        impact = np.where(buy, 1.0, -1.0)*par.Q(volume)*order
        total = total + 2*par.kick(volume)*order
        flow += par.nu*impact

        total = 2*par.lam_inf + (total - 2*par.lam_inf)*np.exp(-par.beta*dt)
        mu = par.mu_bar + (mu - par.mu_bar)*np.exp(-par.switch_rate*dt)
        for path in (d, *(original.d for original in originals)):
            path += (1 - par.nu)*impact
            path *= np.exp(-par.rho*dt)
        regime_1 = regime_1 ^ (rng.random(N_PATHS) < p_switch)

    gain[~done] = (flow + d - d0)[~done]
    return gain, [(o.total_reward(flow), o.bankrupt.mean()) for o in originals]


if __name__ == "__main__":
    par, grid, rows = Params(), Grid(d_min=-10.0, d_max=18.0), []
    for state in STATES:
        kp, km, mu, d = state
        s, region = solve(par, kp - km, grid, keep_region=True)
        U = interpolate(s.U, [locate(s.total, np.array([kp + km])), locate(s.mu, np.array([mu])), locate(s.d, np.array([d]))])[0]
        gain, originals = simulate(par, grid.dt, state, Rule(par, region))
        print(f"(kappa+, kappa-, mu, d) = {state}: U = {U:.3f} on the grid, "
              f"{gain.mean():.3f} +- {gain.std()/np.sqrt(N_PATHS):.3f} by simulation", flush=True)
        for price, (paid, bankrupt) in zip(PRICES, originals):
            reduced = par.C(price + gain, INVENTORY)
            gap = paid - reduced
            rows.append([kp, km, mu, d, price, f"{reduced.mean():.2f}", f"{paid.mean():.2f}", f"{gap.mean():z.3f}",
                         f"{gap.std()/np.sqrt(N_PATHS):.3f}", f"{100*gap.mean()/abs(reduced.mean()):z.2f}", f"{bankrupt:.4f}"])
            print(f"  P0 = {price:5.0f}: reduced {rows[-1][5]:>7s}, original {rows[-1][6]:>7s} ({rows[-1][9]}%), "
                  f"bankruptcy {rows[-1][10]}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS/"full_model.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([[
            "kappa_plus", "kappa_minus", "mu", "d", "initial price", "reward reduced", "reward original", "difference",
            "standard error", "difference (%)", "bankruptcy probability"], *rows])
