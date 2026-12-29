"""Check that the reduced problem amounts to an optimal stopping problem (Section 6.2, paragraph "Numerical scheme").

W = C(d, x) + x U is the value of the optimal stopping problem. It is the value function of the reduced problem if no
trade xi < x improves on it. Otherwise it is a lower bound of the value function.
"""
import numpy as np

SMALLEST_TRADE = 0.01          # smallest trade considered, as a share of the inventory


def sampled_gain(sol, n_states=20000, n_trades=200, seed=11):
    """Largest value of (best trade xi < x, minus W) over random states at t = 0, and share of the states where it is positive."""
    par, rng = sol.par, np.random.default_rng(seed)
    x, d = rng.uniform(0.05, 5.0, n_states), rng.uniform(0.0, 6.0, n_states)
    kp, km = rng.uniform(0.05, 10.0, n_states), rng.uniform(0.05, 10.0, n_states)
    mu = rng.uniform(0.0, 1.0, n_states)

    W = par.C(d, x) + x*sol(kp, km, mu, d)
    best = np.full(n_states, -np.inf)
    for share in SMALLEST_TRADE + (1 - SMALLEST_TRADE)*np.arange(n_trades)/n_trades:
        xi, left = share*x, (1 - share)*x
        impact = par.Q(xi)
        d_after = d - (1 - par.nu)*impact
        value = par.C(d, xi) - par.nu*impact*left + par.C(d_after, left) + left*sol(kp, km, mu, d_after)
        best = np.maximum(best, value)
    return float((best - W).max()), float((best > W).mean())


def bound(par, x_max=5.0, n=1500):
    """Supremum of G over 0 < xi < x <= x_max.

    A trade xi < x exceeds W by at most G(x, xi) - c0, with A(x) = int_0^x Q and theta = (1 - nu)(1 - e^{-rho T}):
        G(x, xi) = A(x) - A(xi) - A(x - xi) - (1 - theta)(x - xi) Q(xi).
    G does not depend on the order flow, hence not on alpha, beta, eta, zeta or on the transition rates.
    """
    def A(x):
        return x*par.Q(x)*par.e/(par.e + 1)

    theta = (1 - par.nu)*(1 - np.exp(-par.rho*par.T))
    best = -np.inf
    for x in np.linspace(0.01, x_max, 500):
        xi = np.concatenate([np.linspace(1e-6, x, n, endpoint=False), x - np.logspace(-8, np.log10(x) - 1e-9, n)])
        xi = xi[(xi > 0) & (xi < x)]
        G = A(x) - A(xi) - A(x - xi) - (1 - theta)*(x - xi)*par.Q(xi)
        best = max(best, G.max())
    return float(best)
