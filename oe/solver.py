"""Backward induction for the reduced problem of Section 6.2.

For the parameters of Table 1 and inventories x <= 5, its value is
    x s + C(d, x) + x U(t, d, kappa_plus, kappa_minus, mu),
where U is the gain per unit of inventory over an immediate liquidation, and does not depend on x. For nu = 0.2 and
rho = 1, this is only a lower bound of the value. Two facts reduce the dimension.

1. An order raises both intensities by the same amount. The imbalance kappa_plus - kappa_minus is therefore never changed
   by an order and equals imb0 e^{-beta t}: there is one independent problem for each initial imbalance imb0.
2. Between two orders the state follows a deterministic flow. In the coordinates
       q = (mu - mu_bar) e^{(psi12 + psi21) t}   and   z = d e^{rho t}
   this flow is constant, so that no interpolation is needed in mu and d. Only the total intensity
   kappa_plus + kappa_minus is interpolated along its flow.

Over a time step dt, an order arrives with probability (kappa_plus + kappa_minus) dt. Its side has the probability given
by the filter, its volume is integrated by quadrature, and the filter is updated by Bayes' rule.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Grid:
    """Numerical settings. The default values are those of the paper."""

    dt: float = 0.01           # time step
    dq: float = 0.01           # step in q
    dz: float = 0.5            # step in z
    n_total: int = 37          # number of nodes for the total intensity
    total_max: float = 26.0    # largest total intensity
    n_volumes: int = 8         # number of quadrature nodes for the volumes
    d_min: float = -4.0        # range of the price deviation (linear extrapolation outside)
    d_max: float = 10.0
    restart_q: bool = False    # restart the coordinate q each time its range has doubled (needed for large transition rates)

    def total_nodes(self):
        return 0.1 + (self.total_max - 0.1)*np.linspace(0, 1, self.n_total)**1.3


class Slice(NamedTuple):
    """U at one time and for one imbalance: U[total, mu, d]."""

    total: np.ndarray
    mu: np.ndarray
    d: np.ndarray
    U: np.ndarray


class ExerciseRegion(NamedTuple):
    """Region {U = 0} at every time step for one imbalance (used by the simulation), on the grids of the solver."""

    total: np.ndarray
    q: np.ndarray
    z: np.ndarray
    z_is_scaled: bool          # True if z = d e^{rho t}, False if z = d
    stop: np.ndarray           # boolean array [time step, total, q, z]


# ---------------------------------------------------------------------- linear interpolation
def locate(nodes, x, extrapolate=False):
    """Index i and weight w such that x = (1 - w) nodes[i] + w nodes[i+1]; x is clipped to the grid unless extrapolate."""
    if not extrapolate:
        x = np.clip(x, nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    return i, (x - nodes[i])/(nodes[i + 1] - nodes[i])


def interpolate(values, points):
    """Multilinear interpolation; points holds one pair (index, weight) of locate for each axis of values."""
    out = 0.0
    for corner in range(2**len(points)):
        weight, index = 1.0, []
        for axis, (i, w) in enumerate(points):
            upper = (corner >> axis) & 1
            index.append(i + upper)
            weight = weight*(w if upper else 1 - w)
        out = out + weight*values[tuple(index)]
    return out


# ---------------------------------------------------------------------- one time step
@njit(cache=True)
def _no_order(U, rows, i_tot, w_tot, i_z, w_z, drift):
    """Value after the deterministic flow over one step: U at the end of the step, plus the change of the deviation."""
    n_tot, _, n_z = U.shape
    F = np.zeros_like(U)
    row = np.empty(n_z)
    for i in range(n_tot):
        a, w = i_tot[i], w_tot[i]
        for m in range(rows[0], rows[1]):
            for k in range(n_z):
                row[k] = (1 - w)*U[a, m, k] + w*U[a + 1, m, k]
            for k in range(n_z):
                b, v = i_z[k], w_z[k]
                F[i, m, k] = (1 - v)*row[b] + v*row[b + 1] - drift[k]
    return F


@njit(cache=True)
def _after_order(F, rows, sign, impact, prob, i_tot, w_tot, i_z, w_z):
    """Mean over the volumes of (price change + value) just after a buy (sign = 1) or sell (sign = -1) order."""
    n_tot, _, n_z = F.shape
    J = np.zeros_like(F)
    row = np.empty(n_z)
    for i in range(n_tot):
        for m in range(rows[0], rows[1]):
            for j in range(len(impact)):
                a, w = i_tot[j, i], w_tot[j, i]
                for k in range(n_z):
                    row[k] = (1 - w)*F[a, m, k] + w*F[a + 1, m, k]
                for k in range(n_z):
                    b, v = i_z[j, k], w_z[j, k]
                    J[i, m, k] += prob[j]*(sign*impact[j] + (1 - v)*row[b] + v*row[b + 1])
    return J


@njit(cache=True)
def _combine(F, J_buy, J_sell, rows, p_buy, p_sell, i_buy, w_buy, i_sell, w_sell, trading):
    """Expected value over the step; with trading, the agent may liquidate, which gives U = 0."""
    n_tot, _, n_z = F.shape
    U = np.zeros_like(F)
    for i in range(n_tot):
        for m in range(rows[0], rows[1]):
            row = m - rows[0]
            pb, ps = p_buy[i, row], p_sell[i, row]
            b, v = i_buy[i, row], w_buy[i, row]
            s, w = i_sell[i, row], w_sell[i, row]
            for k in range(n_z):
                value = ((1 - pb - ps)*F[i, m, k]
                         + pb*((1 - v)*J_buy[i, b, k] + v*J_buy[i, b + 1, k])
                         + ps*((1 - w)*J_sell[i, s, k] + w*J_sell[i, s + 1, k]))
                U[i, m, k] = max(value, 0.0) if trading else value
    return U


# ---------------------------------------------------------------------- backward induction
def _q_nodes(par, growth, dq):
    """Grid of q = (mu - mu_bar) x, for 0 <= mu <= 1 and 1 <= x <= growth. Zero is a node."""
    return dq*np.arange(-np.ceil(par.mu_bar*growth/dq - 1e-9), np.ceil((1 - par.mu_bar)*growth/dq - 1e-9) + 1)


def _q_restarts(par, grid, n_steps):
    """Time steps at which the coordinate q is restarted (the first one is 0)."""
    n = 1
    if grid.restart_q:
        n = max(1, int(np.ceil(par.switch_rate*par.T/np.log(2.0))))
    return [int(round(n_steps*k/n)) for k in range(n)]


def _change_q_grid(U, q_old, q_new, growth, par):
    """At a restart, move U from the grid q_old = mu - mu_bar to the grid q_new = (mu - mu_bar) growth."""
    mu = np.clip(par.mu_bar + q_new/growth, 0.0, 1.0)
    i, w = locate(q_old, mu - par.mu_bar)
    w = w[None, :, None]
    return (1 - w)*U[:, i, :] + w*U[:, i + 1, :]


def solve(par, imb0, grid=Grid(), t_stop=0.0, trading=True, keep_region=False):
    """Solve the problem for the initial imbalance imb0.

    Returns U at time t_stop as a Slice; the imbalance is then imb0 e^{-beta t_stop}. With trading=False, the agent holds
    the inventory until T, which has a closed form and is used as a test. With keep_region=True, also returns the
    ExerciseRegion of all time steps.
    """
    dt = grid.dt
    n_steps, first = int(round(par.T/dt)), int(round(t_stop/dt))
    total = grid.total_nodes()
    volumes, prob = par.volume_quadrature(grid.n_volumes)
    impact, kicks = par.Q(volumes), par.kick(volumes)

    # The deviation is followed along its flow, z = d e^{rho t}, unless its decay is too fast; then z = d.
    scaled = par.rho*par.T <= 1.0
    scale = np.exp(par.rho*par.T) if scaled else 1.0
    z = np.arange(grid.d_min*scale, grid.d_max*scale + 1e-9, grid.dz)
    i_flow, w_flow = locate(z, z if scaled else z*np.exp(-par.rho*dt), extrapolate=True)

    # Interpolation of the total intensity: along the flow, and after an order of each volume.
    i_tot, w_tot = locate(total, 2*par.lam_inf + (total - 2*par.lam_inf)*np.exp(-par.beta*dt))
    i_jump, w_jump = (np.array(a) for a in zip(*[locate(total, total + 2*kick) for kick in kicks]))

    restarts = _q_restarts(par, grid, n_steps)
    q0 = restarts.pop()                                                     # time step at which q = mu - mu_bar
    q = _q_nodes(par, np.exp(par.switch_rate*dt*(n_steps - q0)), grid.dq)
    U = np.zeros((len(total), len(q), len(z)))
    region = []

    for n in range(n_steps - 1, first - 1, -1):
        if n < q0:
            q_end, q_old, q0 = q0, q, restarts.pop()
            growth = np.exp(par.switch_rate*dt*(q_end - q0))
            q = _q_nodes(par, growth, grid.dq)
            U = _change_q_grid(U, q_old, q, growth, par)
        t = n*dt
        shrink = np.exp(-par.switch_rate*dt*(n - q0))                       # mu = mu_bar + shrink q

        # Rows of the grid with 0 <= mu <= 1, and one more on each side. The other rows are not used: going backward in
        # time, this range shrinks until the next restart.
        lo = max(np.searchsorted(q, -par.mu_bar/shrink - 1e-12) - 1, 0)
        hi = min(np.searchsorted(q, (1 - par.mu_bar)/shrink + 1e-12, side="right") + 1, len(q))
        rows = (int(lo), int(hi))
        mu = np.clip(par.mu_bar + shrink*q[lo:hi], 0.0, 1.0)[None, :]

        # Intensities of the two sides in regime 1, of the observed flow, and Bayes' rule.
        imb = imb0*np.exp(-par.beta*t)
        kp = np.maximum(0.5*(total[:, None] + imb), 1e-4)
        km = np.maximum(0.5*(total[:, None] - imb), 1e-4)
        lam_buy = np.maximum(mu*kp + (1 - mu)*km, 1e-12)
        lam_sell = np.maximum(mu*km + (1 - mu)*kp, 1e-12)
        i_buy, w_buy = locate(q, (mu*kp/lam_buy - par.mu_bar)/shrink)
        i_sell, w_sell = locate(q, (mu*km/lam_sell - par.mu_bar)/shrink)

        # Deviation: change over the step without order, and jump (1 - nu) Q(v) of an order.
        d = z*np.exp(-par.rho*t) if scaled else z
        drift = d*(1 - np.exp(-par.rho*dt))
        jump = (1 - par.nu)*impact*(np.exp(par.rho*t) if scaled else 1.0)
        i_up, w_up = (np.array(a) for a in zip(*[locate(z, z + j, extrapolate=True) for j in jump]))
        i_down, w_down = (np.array(a) for a in zip(*[locate(z, z - j, extrapolate=True) for j in jump]))

        F = _no_order(U, rows, i_tot, w_tot, i_flow, w_flow, drift)
        J_buy = _after_order(F, rows, 1.0, impact, prob, i_jump, w_jump, i_up, w_up)
        J_sell = _after_order(F, rows, -1.0, impact, prob, i_jump, w_jump, i_down, w_down)
        U = _combine(F, J_buy, J_sell, rows, lam_buy*dt, lam_sell*dt, i_buy, w_buy, i_sell, w_sell, trading)
        if keep_region:
            region.append(U <= 0.0)

    # Filter nodes in [0, 1] at time t_stop.
    mu = par.mu_bar + q*np.exp(-par.switch_rate*dt*(first - q0))
    inside = (mu >= -1e-9) & (mu <= 1 + 1e-9)
    d = z*np.exp(-par.rho*t_stop) if scaled else z
    out = Slice(total, mu[inside], d, U[:, inside, :])
    if keep_region:
        return out, ExerciseRegion(total, q, z, scaled, np.stack(region[::-1]))
    return out
