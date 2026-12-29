"""Numbers of Tables 2 and 3, and check of the optimal stopping problem; written to results/.

Usage: python scripts/make_tables.py      (Table 3 and the check need data/<case>.npz, see scripts/solve.py)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oe.cases import CASES, PARAMETER_SETS, TRANSITION_RATES
from oe.model import Params
from oe.solution import RESULTS, Solution
from oe.solver import Grid, interpolate, locate, solve
from oe.stopping import bound, sampled_gain

KAPPA = np.linspace(0.05, 10, 241)
MINUS, PLUS = np.meshgrid(KAPPA, KAPPA)


def write(name, header, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS/name, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    print(f"\nresults/{name}\n" + "\n".join("  ".join(f"{v:>22s}" for v in row) for row in [header, *rows]), flush=True)


def table2():
    """U at t = 0, d = 1, (kappa_plus, kappa_minus) = (6, 3), for several discretisations."""
    wide = dict(d_min=-10.0, d_max=18.0)
    grids = {"dt=0.01": Grid(**wide), "dt=0.005": Grid(dt=0.005, **wide), "dt=0.0025": Grid(dt=0.0025, **wide),
             "dt=0.005, finer grids": Grid(dt=0.005, n_total=61, dz=0.25, **wide)}
    rows = []
    for name, grid in grids.items():
        s = solve(Params(), 3.0, grid)
        U = [interpolate(s.U, [locate(s.total, np.array([9.0])), locate(s.mu, np.array([mu])), locate(s.d, np.array([1.0]))])[0]
             for mu in (0.9, 0.5)]
        rows.append([name, *(f"{u:.3f}" for u in U)])
    write("table2.csv", ["discretisation", "U(mu=0.9)", "U(mu=0.5)"], rows)


def table3():
    """Trade share of Figure 3 (left) and threshold mu* of Figure 4 (left)."""
    rows = []
    for name in [*PARAMETER_SETS, *TRANSITION_RATES]:
        sol = Solution(name)
        share = (sol.liquidation_margin(PLUS, MINUS, 0.9, 1.0) > 0).mean()
        rows.append([name, f"{2*sol.par.alpha/sol.par.beta:.1f}", f"{share:.3f}", f"{sol.threshold(5, 1, 5.0):.3f}"])
    write("table3.csv", ["case", "2 alpha/beta", "trade share", "mu*"], rows)


def stopping_check():
    """The computed value is the value function when sup G < c0; the last two columns are a check on sampled states."""
    rows = []
    for name in [*PARAMETER_SETS, *TRANSITION_RATES]:
        sol = Solution(name)
        gain, frequency = sampled_gain(sol)
        rows.append([name, f"{bound(sol.par):.2e}", f"{sol.par.c0:g}", f"{gain:.2f}", f"{100*frequency:.2f}%"])
    write("stopping_check.csv", ["case", "sup G", "c0", "largest gain of a trade xi < x", "states where positive"], rows)


if __name__ == "__main__":
    stopping_check()
    table2()
    table3()
