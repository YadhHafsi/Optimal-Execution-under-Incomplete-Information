"""Tests of the solver on cases with a known answer. Usage: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oe.inventory import solve as solve_inventory
from oe.model import Params
from oe.solution import end_of_zero_region
from oe.solver import Grid, interpolate, locate, solve
from oe.stopping import bound


def at(s, total, mu, d):
    return interpolate(s.U, [locate(s.total, np.array([total])), locate(s.mu, np.array([mu])),
                             locate(s.d, np.array([d]), extrapolate=True)])[0]


def hold_until_T(par, imb0, mu, d):
    """E[P_T - P_0] if the agent never trades before T, in closed form up to a one-dimensional integral."""
    s, limit = par.switch_rate, 2*par.mu_bar - 1

    def drift(t):
        regime = limit + (2*mu - 1 - limit)*np.exp(-s*t)
        return regime*imb0*np.exp(-par.beta*t)*(par.nu + (1 - par.nu)*np.exp(-par.rho*(par.T - t)))

    return d*(np.exp(-par.rho*par.T) - 1) + par.mean_impact*quad(drift, 0, par.T)[0]


@pytest.mark.parametrize("rates", [(0.0, 0.0), (0.2, 0.2), (1.0, 1.0), (0.1, 0.3)])
@pytest.mark.parametrize("imb0", [4.0, -3.0])
def test_hold_until_T(rates, imb0):
    """Without stopping, the scheme converges to the closed form at the first order in the time step."""
    par = Params(psi12=rates[0], psi21=rates[1])
    errors = []
    for dt in (0.04, 0.02):
        s = solve(par, imb0, Grid(dt=dt, n_total=15, restart_q=True), stopping=False)
        errors.append(abs(at(s, 8.0, 0.9, 1.0) - hold_until_T(par, imb0, 0.9, 1.0)))
    assert errors[1] < 0.12
    assert 1.7 < errors[0]/errors[1] < 2.3


def test_exchange_of_the_regimes():
    """Exchanging the two regimes exchanges the rates, the two sides of the order flow and mu with 1 - mu."""
    grid = Grid(dt=0.04, n_total=15)
    a = solve(Params(psi12=0.1, psi21=0.3), 3.0, grid)
    b = solve(Params(psi12=0.3, psi21=0.1), -3.0, grid)
    np.testing.assert_allclose(a.U, b.U[:, ::-1, :], atol=1e-10)


def test_restart_of_the_filter_grid():
    a, b = (at(solve(Params(), 3.0, Grid(restart_q=r)), 9.0, 0.9, 1.0) for r in (False, True))
    assert a == pytest.approx(b, abs=5e-3)


def test_values_of_table_2():
    s = solve(Params(), 3.0, Grid(d_min=-10.0, d_max=18.0))
    assert at(s, 9.0, 0.9, 1.0) == pytest.approx(8.636, abs=6e-4)
    assert at(s, 9.0, 0.5, 1.0) == pytest.approx(2.230, abs=6e-4)


def test_shape_of_U():
    """U is nonnegative, non-decreasing in mu for a positive imbalance, and non-increasing and Lipschitz in d."""
    par = Params()
    s = solve(par, 3.0, Grid(dt=0.04))
    feasible = s.U[s.total >= 3.0]
    slope = np.diff(feasible, axis=2)/np.diff(s.d)
    assert feasible.min() >= 0
    assert np.diff(feasible, axis=1).min() > -1e-9
    assert slope.max() < 1e-9 and slope.min() > -(1 - np.exp(-par.rho*par.T)) - 1e-9


def test_quadrature_of_the_volumes():
    par = Params()
    v, w = par.volume_quadrature(8)
    assert w @ par.Q(v) == pytest.approx(par.mean_impact, rel=2e-3)


def test_optimal_stopping_problem():
    """With Table 1, the reduced problem amounts to an optimal stopping problem: sup G < 10^-3 < c0."""
    assert bound(Params()) < 1e-3 < Params().c0


def test_end_of_zero_region():
    mu = np.linspace(0, 1, 11)
    assert end_of_zero_region(mu, np.maximum(mu - 0.34, 0)) == pytest.approx(0.34)
    assert end_of_zero_region(mu, np.zeros(11)) == 1.0
    assert end_of_zero_region(mu, 1 + mu) == 0.0


def test_inventory_as_a_state():
    """For rho = 1, splitting never pays (sup G < c0): the solver of Figure 7 sells all or nothing and gives the same U."""
    par, inventory = Params(rho=1.0), np.arange(1.0, 6.0)
    grid = Grid(dt=0.04, dq=0.05, n_total=12, total_max=16.0, d_min=-4, d_max=10)
    assert bound(par) < par.c0
    solution, total, policy = solve_inventory(par, 4.0, grid.total_nodes()[6], grid, inventory)
    gain = solution.u + ((par.cost(inventory) + par.c0)/inventory)[:, None, None]
    assert np.allclose(gain, solve(par, 4.0, grid).U[6], atol=1e-10)
    assert all(set(np.unique(policy[:, i])) <= {0, i + 1} for i in range(len(inventory)))
