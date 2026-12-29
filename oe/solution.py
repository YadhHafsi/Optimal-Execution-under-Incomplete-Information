"""Stored solutions: computation over all the imbalances, interpolation and liquidation thresholds."""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from oe.cases import CASES, IMBALANCES, LATER_IMBALANCES, LATER_TIMES, ORDER_SIZES
from oe.inventory import InventorySolution
from oe.solver import interpolate, locate, solve

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, FIGURES = ROOT/"data", ROOT/"results", ROOT/"figures"


def _run(job):
    par, grid, imb0, t = job
    return solve(par, imb0, grid, t_stop=t)


def compute(name, workers):
    """Solve the case `name` for all the imbalances and write data/<name>.npz."""
    par, grid = CASES[name]
    imbalances = IMBALANCES if par.symmetric else [-v for v in IMBALANCES[:0:-1]] + IMBALANCES
    jobs = [(par, grid, imb, 0.0) for imb in imbalances]
    later = [(imb, t) for imb in LATER_IMBALANCES for t in LATER_TIMES] if name == "table1" else []
    jobs += [(par, grid, imb*np.exp(par.beta*t), t) for imb, t in later]
    with ProcessPoolExecutor(workers) as pool:
        slices = list(pool.map(_run, jobs))

    start = slices[:len(imbalances)]
    out = dict(imbalance=np.array(imbalances), total=start[0].total, mu=start[0].mu, d=start[0].d,
               U=np.stack([s.U for s in start]).astype(np.float32),
               settings=json.dumps(dict(params=asdict(par), grid=asdict(grid))))
    for (imb, t), s in zip(later, slices[len(imbalances):]):
        out.update({f"t{t:g}_imb{imb:g}_{key}": value for key, value in (("mu", s.mu), ("d", s.d), ("U", s.U.astype(np.float32)))})
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA/f"{name}.npz", **out)


def save_order_sizes(c, imb0, solution):
    """Write the solution of Figure 7 for one impact parameter c and one initial imbalance."""
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA/f"order_sizes_c{c:g}_imb{imb0:g}.npz",
                        **{key: getattr(solution, key) for key in ("inventory", "mu", "d", "u", "wait")})


def load_order_sizes(c, imb0):
    path = DATA/f"order_sizes_c{c:g}_imb{imb0:g}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/solve_order_sizes.py` first")
    with np.load(path) as f:
        return InventorySolution(ORDER_SIZES.params[c], **{key: f[key] for key in f.files})


def end_of_zero_region(mu, u, tol=1e-7):
    """End of the region {u = 0} of a non-decreasing function given at the nodes mu.

    The end is located inside a cell by extrapolating the first two positive values. Returns 1 if u vanishes everywhere
    and 0 if it is positive everywhere.
    """
    positive = np.flatnonzero(u > tol)
    if len(positive) == 0:
        return 1.0
    i = positive[0]
    if i == 0:
        return 0.0
    if i + 1 < len(mu) and u[i + 1] > u[i]:
        root = mu[i] - u[i]*(mu[i + 1] - mu[i])/(u[i + 1] - u[i])
        return float(np.clip(root, mu[i - 1], mu[i]))
    return float(mu[i - 1])


class Solution:
    """U at t = 0 for one case, as a function of (kappa_plus, kappa_minus, mu, d)."""

    def __init__(self, name):
        path = DATA/f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `python scripts/solve.py {name}` first")
        with np.load(path) as f:
            self._data = {key: f[key] for key in f.files}
        self.par, grid = CASES[name]
        if json.loads(str(self._data["settings"])) != json.loads(json.dumps(dict(params=asdict(self.par), grid=asdict(grid)))):
            raise ValueError(f"{path} was computed with other parameters: run `python scripts/solve.py {name}` again")
        self.imbalance, self.total, self.mu, self.d = (self._data[k] for k in ("imbalance", "total", "mu", "d"))
        self.U = self._data["U"].astype(float)

    def __call__(self, kappa_plus, kappa_minus, mu, d):
        kappa_plus, kappa_minus, mu, d = np.broadcast_arrays(
            *[np.asarray(v, float) for v in (kappa_plus, kappa_minus, mu, d)])
        imb, total = kappa_plus - kappa_minus, kappa_plus + kappa_minus
        if self.par.symmetric:
            mu, imb = np.where(imb < 0, 1 - mu, mu), np.abs(imb)
        return interpolate(self.U, [locate(self.imbalance, imb), locate(self.total, total), locate(self.mu, mu),
                                    locate(self.d, d, extrapolate=True)])

    def threshold(self, kappa_plus, kappa_minus, d):
        """Liquidation threshold in mu at t = 0.

        The agent liquidates below it if kappa_plus > kappa_minus, and above it if kappa_plus < kappa_minus.
        """
        if kappa_plus < kappa_minus:                                        # U is non-increasing in mu: use 1 - mu
            belief = 1 - self.mu[::-1]
            return 1 - end_of_zero_region(belief, self(kappa_plus, kappa_minus, 1 - belief, d))
        return end_of_zero_region(self.mu, self(kappa_plus, kappa_minus, self.mu, d))

    def later_threshold(self, imb, total, t, d):
        """Threshold at a later time t of LATER_TIMES, for an imbalance of LATER_IMBALANCES at that time."""
        mu, d_nodes, U = (self._data[f"t{t:g}_imb{imb:g}_{key}"] for key in ("mu", "d", "U"))
        U = np.moveaxis(U.astype(float), 1, 2)                              # U[total, d, mu]
        return end_of_zero_region(mu, interpolate(U, [locate(self.total, np.array([total])),
                                                      locate(d_nodes, np.array([d]), extrapolate=True)])[0])

    def liquidation_margin(self, kappa_plus, kappa_minus, mu, d):
        """Positive where the agent liquidates at t = 0.

        The threshold is computed at the nodes of (imbalance, total intensity) and interpolated between them, which gives
        smooth boundaries.
        """
        i, w = locate(self.d, d, extrapolate=True)
        U = (1 - w)*self.U[..., i] + w*self.U[..., i + 1]
        nodes = np.array([[end_of_zero_region(self.mu, u) if imb >= 0 else end_of_zero_region(1 - self.mu[::-1], u[::-1])
                           for u in rows] for imb, rows in zip(self.imbalance, U)])
        imb, total = np.asarray(kappa_plus - kappa_minus), np.asarray(kappa_plus + kappa_minus)
        belief = np.where(imb < 0, 1 - mu, mu)                              # probability of the regime favourable to the price
        return interpolate(nodes, [locate(self.imbalance, np.abs(imb) if self.par.symmetric else imb),
                                   locate(self.total, total)]) - belief
