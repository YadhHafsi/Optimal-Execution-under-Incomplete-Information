# Optimal Liquidation with Hidden Liquidity Regimes and Self-Exciting Order Flow

Code for the numerical results of the paper by Etienne Chevalier, Yadh Hafsi and Vathana Ly Vath
([arXiv:2411.04616](https://arxiv.org/abs/2411.04616), first circulated as *Optimal Execution under Incomplete Information*).

An agent liquidates an inventory while the order flow follows a marked Hawkes process modulated by a hidden Markov chain.
The agent observes the orders only, and filters the hidden regime.

## Method

Section 6.2 of the paper replaces the liquidation problem by a reduced problem, in which the paths where bankruptcy occurs
before $T$ are neglected. `oe/solver.py` solves it by backward induction on a grid. At each time step, the expectation over the
volume of an incoming order is computed by quadrature, and the filter is updated by Bayes' rule. For the parameters of Table 1
and inventories $x\leq5$, the gain per unit of inventory does not depend on the inventory, which is therefore not a variable of
this solver: `oe/stopping.py` checks this.

The solver returns the gain per unit of inventory of the optimal strategy over an immediate liquidation, called `U` in the
code. The agent liquidates where this gain is zero, and waits elsewhere.

For $\nu=0.2$ and $\rho=1$, the computed value is only a lower bound of the value function.

Figure 7 is computed for a mostly transient, square-root impact ($\nu=0.2$, $\rho=1$, $e=2$) and larger inventories.
`oe/inventory.py` then solves the reduced problem with the inventory as a state variable, and optimises the size of each trade.

## Installation

Python 3.13 (version used for the results below).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
python scripts/run_all.py      # everything, about 40 minutes on 2 cores
python -m pytest               # tests of the solver, about 30 seconds
```

`run_all.py` calls the scripts below, which can also be run one by one from the root of the repository. The solutions (about
200 MB) are written to `data/`, which is not versioned; the tables and figures are versioned.

| Script | Output | In the paper |
|---|---|---|
| `scripts/solve.py [case ...]` | `data/<case>.npz` | solutions used by the tables and figures |
| `scripts/solve_order_sizes.py` | `data/order_sizes_*.npz` | solutions used by Figure 7 |
| | `results/order_sizes_check.csv` | accuracy of the reduced problem for Figure 7, Section 6.2 |
| `scripts/make_tables.py` | `results/table2.csv` | Table 2 |
| | `results/table3.csv` | Table 3 |
| | `results/stopping_check.csv` | check of the solution for inventories $x\leq5$ |
| `scripts/make_figures.py` | `figures/exercise_region_intensities.pdf` | Figure 3 |
| | `figures/exercise_region_filter_inventory.pdf` | Figure 4 |
| | `figures/appendix_thresholds.pdf` | Figure 5 |
| | `figures/market_impact.pdf` | Figure 6 |
| | `figures/order_sizes.pdf` | Figure 7 |
| | `figures/appendix_parameters.pdf` | Figure 8 |
| | `figures/appendix_transition_rates.pdf` | Figure 9 |
| | `figures/appendix_parameters_nu02_times.pdf` | Figure 10 |
| | `results/thresholds.csv` | thresholds of Figures 8 and 9 |
| `scripts/filter_path.py` | `figures/filter_paths.pdf` | Figure 2 |
| `scripts/check_full_model.py` | `results/full_model.csv` | accuracy of the reduced problem, Section 6.2 |

Figure 1 is an illustration and is not produced by this repository.

## Structure

```
oe/model.py       parameters (Table 1), price impact, reward, order volumes
oe/solver.py      backward induction, for equal or unequal transition rates
oe/inventory.py   the same problem with the inventory as a state variable (Figure 7)
oe/solution.py    stored solutions, interpolation, liquidation thresholds
oe/stopping.py    check of the solution for inventories x <= 5
oe/cases.py       parameter sets of the paper and their numerical settings
oe/plotting.py    common format of the figures
scripts/          one script per group of results
tests/            closed form when the agent waits until T, exchange of the regimes, values of Table 2, shape of U
legacy/           neural-network scheme of the first version, kept for reference
```

## Using the solver

```python
from oe.model import Params
from oe.solver import Grid, solve

s = solve(Params(beta=1.0), imb0=4.0, grid=Grid())     # kappa_plus - kappa_minus = 4 at t = 0
s.U                                                    # U[total intensity, mu, d] on the nodes s.total, s.mu, s.d
```

A new parameter set is added in `oe/cases.py`, and solved with `python scripts/solve.py <name>`. For large transition rates, use
`Grid(restart_q=True)`: the grid of the filter otherwise grows like $e^{(\psi_{12}+\psi_{21})T}$.
