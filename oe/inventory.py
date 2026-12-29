"""Reduced problem with the inventory as a state variable: the size of each trade is optimised (Figure 7).

For each inventory x of a regular grid, u_x(t, total intensity, mu, d) is the value of the reduced problem per unit of
inventory, minus the current price P = S + D. A trade xi < x moves the inventory to x - xi, another node of the grid.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.interpolate import RegularGridInterpolator

from oe import solver
from oe.solver import locate


@njit(cache=True)
def _trade_all(best, size, value, x, lo, hi):
    for i in range(best.shape[0]):
        for m in range(lo, hi):
            for k in range(best.shape[2]):
                if value >= best[i, m, k]:
                    best[i, m, k], size[i, m, k] = value, x


@njit(cache=True)
def _trade_part(best, size, u_left, i_z, w_z, constant, share_left, xi, lo, hi):
    for i in range(best.shape[0]):
        for m in range(lo, hi):
            for k in range(best.shape[2]):
                j, w = i_z[k], w_z[k]
                value = constant + share_left*((1 - w)*u_left[i, m, j] + w*u_left[i, m, j + 1])
                if value > best[i, m, k]:
                    best[i, m, k], size[i, m, k] = value, xi


@dataclass
class InventorySolution:
    """Values at t = 0 for one initial total intensity: u and wait have the axes (inventory, mu, d)."""
    par: object
    inventory: np.ndarray
    mu: np.ndarray
    d: np.ndarray
    u: np.ndarray                                        # optimal strategy
    wait: np.ndarray                                     # best strategy without a trade at t = 0

    def order_size(self, x, mu, d, n_sizes=200):
        """Size of the first trade at the inventories x and the filter values mu (zero where the agent waits).

        The size is maximised over n_sizes multiples of x/n_sizes, with the values interpolated between the nodes.
        """
        par, all_sold = self.par, -(self.par.cost(self.inventory) + self.par.c0)/self.inventory

        def gain(values):                                # gain over an immediate liquidation, zero for x = 0
            g = self.inventory[:, None, None]*(values - all_sold[:, None, None])
            return RegularGridInterpolator((np.r_[0, self.inventory], self.mu, self.d), np.concatenate([np.zeros_like(g[:1]), g]),
                                           bounds_error=False, fill_value=None)

        optimal, wait = gain(self.u), gain(self.wait)
        X, M = np.meshgrid(x, mu)
        best, size = np.zeros(X.shape), X.copy()
        for xi in (X*k/n_sizes for k in range(1, n_sizes)):
            left = X - xi
            value = (par.cost(X) - par.cost(xi) - par.cost(left) - par.c0 - par.Q(xi)*left
                     + optimal(np.stack([left, M, d - (1 - par.nu)*par.Q(xi)], -1)))
            better = value > best
            best[better], size[better] = value[better], xi[better]
        return np.where(best > wait(np.stack([X, M, np.full(X.shape, d)], -1)), size, 0.0)


def solve(par, imb0, total0, grid, inventory):
    """Backward induction, for kappa_plus - kappa_minus = imb0 at t = 0 and equal transition rates.

    Returns the InventorySolution at the initial total intensity total0, the nodes of the total intensity, and the trades
    policy[time step, inventory, total intensity, mu (51 values), d], in number of steps of the inventory grid.
    """
    if not par.symmetric:
        raise NotImplementedError("equal transition rates only")
    dt, step = grid.dt, inventory[0]
    total = grid.total_nodes()
    volumes, probabilities = par.volume_quadrature(grid.n_volumes)
    impact, kicks = par.Q(volumes), par.kick(volumes)
    d = np.arange(grid.d_min, grid.d_max + 1e-9, grid.dz)
    decay = 1 - np.exp(-par.rho*dt)
    flow_d = locate(d, d*np.exp(-par.rho*dt), extrapolate=True)
    flow_total = locate(total, 2*par.lam_inf + (total - 2*par.lam_inf)*np.exp(-par.beta*dt))
    i_kick, w_kick = (np.array(a) for a in zip(*[locate(total, total + 2*k) for k in kicks]))
    i_buy, w_buy = (np.array(a) for a in zip(*[locate(d, d + (1 - par.nu)*j, extrapolate=True) for j in impact]))
    i_sell, w_sell = (np.array(a) for a in zip(*[locate(d, d - (1 - par.nu)*j, extrapolate=True) for j in impact]))
    own_impact = [locate(d, d - (1 - par.nu)*float(par.Q(xi)), extrapolate=True) for xi in inventory]
    q = solver._q_nodes(par, np.exp(par.switch_rate*par.T), grid.dq)       # mu = mu_bar + exp(-switch_rate t) q
    n_steps = int(round(par.T/dt))
    policy = np.zeros((n_steps, len(inventory), len(total), 51, len(d)), np.uint8)
    all_sold = -(par.cost(inventory) + par.c0)/inventory
    u = [np.full((len(total), len(q), len(d)), value) for value in all_sold]

    for n in range(n_steps - 1, -1, -1):
        t = n*dt
        shrink = np.exp(-par.switch_rate*t)
        lo = int(max(np.searchsorted(q, -par.mu_bar/shrink - 1e-12) - 1, 0))
        hi = int(min(np.searchsorted(q, (1 - par.mu_bar)/shrink + 1e-12, side="right") + 1, len(q)))
        rows, mu = (lo, hi), np.clip(par.mu_bar + shrink*q[lo:hi], 0, 1)[None, :]
        imb = imb0*np.exp(-par.beta*t)
        plus, minus = np.maximum(0.5*(total[:, None] + imb), 1e-4), np.maximum(0.5*(total[:, None] - imb), 1e-4)
        rate_buy, rate_sell = np.maximum(mu*plus + (1 - mu)*minus, 1e-12), np.maximum(mu*minus + (1 - mu)*plus, 1e-12)
        bayes_buy = locate(q, (mu*plus/rate_buy - par.mu_bar)/shrink)
        bayes_sell = locate(q, (mu*minus/rate_sell - par.mu_bar)/shrink)
        columns = np.clip(np.rint(50*mu[0]).astype(int), 0, 50)
        new, wait = [], []
        for a, x in enumerate(inventory):
            flow = solver._no_order(u[a], rows, *flow_total, *flow_d, d*decay)
            buy = solver._after_order(flow, rows, 1.0, impact, probabilities, i_kick, w_kick, i_buy, w_buy)
            sell = solver._after_order(flow, rows, -1.0, impact, probabilities, i_kick, w_kick, i_sell, w_sell)
            best = solver._combine(flow, buy, sell, rows, rate_buy*dt, rate_sell*dt, *bayes_buy, *bayes_sell, False)
            if n == 0:
                wait.append(best.copy())
            size = np.zeros_like(best)
            _trade_all(best, size, all_sold[a], x, lo, hi)
            for b in range(a):
                xi, left = inventory[b], inventory[a - b - 1]
                constant = -(float(par.cost(xi)) + par.c0 + float(par.Q(xi))*left)/x
                _trade_part(best, size, new[a - b - 1], *own_impact[b], constant, left/x, xi, lo, hi)
            policy[n, a][:, columns] = np.rint(size[:, lo:hi]/step).astype(np.uint8)
            new.append(best)
        u = new

    inside = (q >= -par.mu_bar - 1e-9) & (q <= 1 - par.mu_bar + 1e-9)
    i = int(np.abs(total - total0).argmin())
    if abs(total[i] - total0) > 1e-9:
        raise ValueError("total0 must be a node of the grid of the total intensity")
    at_start = [np.stack([v[i][inside] for v in values]) for values in (u, wait)]
    return InventorySolution(par, inventory, par.mu_bar + q[inside], d, *at_start), total, policy
