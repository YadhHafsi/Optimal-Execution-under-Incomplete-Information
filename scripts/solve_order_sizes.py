"""Solve the reduced problem of Figure 7, with the inventory as a state variable, and check it by simulation.

Writes data/order_sizes_c<c>_imb<imbalance>.npz, and results/order_sizes_check.csv: the reward of the computed strategy in the
original problem, with bankruptcy and the price floor, and in the reduced problem, for the same paths. About 6 minutes and
4 GB of memory on 2 cores.

Usage: python scripts/solve_order_sizes.py
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oe.cases import ORDER_SIZES as CASE
from oe.inventory import solve
from oe.solution import RESULTS, save_order_sizes

STATES = {4.0: [(5.0, 1.0, 0.5), (5.0, 1.0, 0.65), (5.0, 1.0, 0.9)], 0.0: [(3.0, 3.0, 0.5)]}   # (kappa_plus, kappa_minus, mu)
PRICES = [40.0, 60.0, 80.0, 120.0]                       # initial prices P_0 = s + d
INVENTORY, FLOOR, N_PATHS, SEED = 100.0, 0.01, 100000, 1


def nearest(nodes, x):
    i = np.clip(np.searchsorted(nodes, x), 1, len(nodes) - 1)
    return np.where(x - nodes[i - 1] < nodes[i] - x, i - 1, i)


class Paths:
    """Paths of the agent in the original problem, or in the reduced one if price is None (its price is then P - P_0)."""

    def __init__(self, par, price):
        self.par, self.reduced = par, price is None
        self.s = (0.0 if self.reduced else price) - CASE.d
        self.d, self.own_impact = np.full(N_PATHS, CASE.d), np.zeros(N_PATHS)
        self.x, self.paid = np.full(N_PATHS, INVENTORY), np.zeros(N_PATHS)
        self.bankrupt = np.zeros(N_PATHS, bool)          # bankruptcy before the end of the liquidation

    def price(self, flow):
        return self.s + flow + self.own_impact + self.d

    def update_bankruptcy(self, flow):
        if not self.reduced:
            self.bankrupt |= (self.x > 1e-9) & (self.price(flow) <= 0)

    def trade(self, policy, i_total, i_mu, d_nodes, flow):
        self.update_bankruptcy(flow)
        par, step = self.par, CASE.inventory[0]
        for _ in range(3):                               # several trades may follow each other at one date
            i = np.flatnonzero(~self.bankrupt & (self.x > 1e-9))
            i_x = np.ceil(self.x[i]/step - 1e-9).astype(int) - 1
            i_d = np.clip(np.rint((self.d[i] - d_nodes[0])/(d_nodes[1] - d_nodes[0])).astype(int), 0, len(d_nodes) - 1)
            xi = np.minimum(policy[i_x, i_total[i], i_mu[i], i_d]*step, self.x[i])
            i, xi = i[xi > 0], xi[xi > 0]
            price = self.price(flow)[i]
            if not self.reduced:                         # the trade leaves the price at or above the floor
                xi = np.minimum(xi, par.c*np.maximum(price - FLOOR, 0.0)**par.e/par.e)
                keep = (xi > 0) & (par.C(price, xi) > 0)
                i, xi, price = i[keep], xi[keep], price[keep]
            if len(i) == 0:
                return
            self.paid[i] += par.C(price, xi)
            self.x[i] -= xi
            self.own_impact[i] -= par.nu*par.Q(xi)
            self.d[i] -= (1 - par.nu)*par.Q(xi)

    def total_reward(self, flow):
        """Adds the reward of the remaining inventory, sold or (in the original problem) abandoned at the terminal time."""
        self.update_bankruptcy(flow)
        par, price, left = self.par, self.price(flow), self.x > 1e-9
        x = np.where(left, self.x, 1.0)
        reward = par.C(price, x)
        if not self.reduced:
            available = par.c*np.maximum(price, 0.0)**(par.e + 1)/(par.e*(par.e + 1)) - par.c0
            reward = np.maximum(np.where(par.Q(x) <= price, reward, available), 0.0)*~self.bankrupt
        return self.paid + np.where(left, reward, 0.0)


def simulate(par, state, total_nodes, d_nodes, policy):
    kp0, km0, mu0 = state
    dt = CASE.grid.dt
    rng = np.random.default_rng(SEED)
    total, mu = np.full(N_PATHS, kp0 + km0), np.full(N_PATHS, mu0)
    regime_1, flow = rng.random(N_PATHS) < mu0, np.zeros(N_PATHS)
    problems = [Paths(par, price) for price in (None, *PRICES)]
    for n in range(int(round(par.T/dt))):
        i_total, i_mu = nearest(total_nodes, total), np.rint(50*mu).astype(int)
        for problem in problems:
            problem.trade(policy[n], i_total, i_mu, d_nodes, flow)
        imb = (kp0 - km0)*np.exp(-par.beta*n*dt)
        kp, km = np.maximum(0.5*(total + imb), 1e-4), np.maximum(0.5*(total - imb), 1e-4)
        order = rng.random(N_PATHS) < total*dt
        buy = rng.random(N_PATHS) < np.where(regime_1, kp, km)/(kp + km)
        volume = rng.exponential(1/par.zeta, N_PATHS)
        rate_buy = mu*kp + (1 - mu)*km
        mu = np.where(order, np.where(buy, mu*kp/rate_buy, mu*km/(kp + km - rate_buy)), mu)
        impact = np.where(buy, 1.0, -1.0)*par.Q(volume)*order
        total = total + 2*par.kick(volume)*order
        flow += par.nu*impact
        total = 2*par.lam_inf + (total - 2*par.lam_inf)*np.exp(-par.beta*dt)
        mu = par.mu_bar + (mu - par.mu_bar)*np.exp(-par.switch_rate*dt)
        for problem in problems:
            problem.d = (problem.d + (1 - par.nu)*impact)*np.exp(-par.rho*dt)
        regime_1 ^= rng.random(N_PATHS) < 0.5*(1 - np.exp(-par.switch_rate*dt))
    return [(problem.total_reward(flow), problem.bankrupt.mean()) for problem in problems]


def run(job):
    c, imb0 = job
    par = CASE.params[c]
    solution, total_nodes, policy = solve(par, imb0, CASE.total, CASE.grid, CASE.inventory)
    save_order_sizes(c, imb0, solution)
    rows = []
    for state in STATES[imb0]:
        (reduced, _), *originals = simulate(par, state, total_nodes, solution.d, policy)
        value = np.interp(state[2], solution.mu, solution.u[-1, :, np.abs(solution.d - CASE.d).argmin()])
        print(f"c = {c:g}, (kappa+, kappa-, mu) = {state}: value - x P_0 = {INVENTORY*value:.1f} on the grid, "
              f"{reduced.mean():.1f} +- {reduced.std()/np.sqrt(N_PATHS):.1f} by simulation", flush=True)
        for price, (paid, bankrupt) in zip(PRICES, originals):
            r = reduced + INVENTORY*price
            rows.append([f"{c:g}", *(f"{v:g}" for v in state), f"{price:g}", f"{r.mean():.1f}", f"{paid.mean():.1f}",
                         f"{100*(paid - r).mean()/r.mean():z.3f}", f"{bankrupt:.4f}"])
    return rows


if __name__ == "__main__":
    jobs = [(c, imb0) for c in CASE.params for imb0 in STATES]
    with ProcessPoolExecutor(min(2, os.cpu_count())) as pool:
        rows = [row for part in pool.map(run, jobs) for row in part]
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS/"order_sizes_check.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([[
            "c", "kappa_plus", "kappa_minus", "mu", "initial price", "reward reduced", "reward original", "difference (%)",
            "bankruptcy before the end of the liquidation"], *rows])
    print("results/order_sizes_check.csv")
