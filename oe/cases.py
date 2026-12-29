"""Parameter sets of the paper, with the numerical settings used for each of them."""
from dataclasses import dataclass, field, replace

import numpy as np

from oe.model import Params
from oe.solver import Grid

# Table 3 and Figure 8. The range of the deviation is wider for Table 1, whose solution is shown up to d = 12.5.
PARAMETER_SETS = {
    "table1": (Params(), Grid(d_min=-10.0, d_max=18.0)),
    "c_0.7": (Params(c=0.7), Grid()),
    "eta_0.5": (Params(eta=0.5), Grid()),
    "beta_1": (Params(beta=1.0), Grid()),
    "nu_0.5": (Params(nu=0.5), Grid()),
    "c0_0.5": (Params(c0=0.5), Grid()),
    "nu_0.2_rho_1": (Params(nu=0.2, rho=1.0), Grid(d_min=-12.0, d_max=16.0)),
}

# Table 3 and Figure 9: transition rates (psi12, psi21).
RATES = {
    "rates_0_0": (0.0, 0.0),
    "rates_0.1_0.1": (0.1, 0.1),
    "rates_0.2_0.2": (0.2, 0.2),
    "rates_0.5_0.5": (0.5, 0.5),
    "rates_1_1": (1.0, 1.0),
    "rates_0.1_0.3": (0.1, 0.3),
    "rates_0.3_0.1": (0.3, 0.1),
}
TRANSITION_RATES = {name: (Params(psi12=a, psi21=b), Grid(restart_q=True)) for name, (a, b) in RATES.items()}

# Figure 10: nu = 0.2 and rho = 1 at later times t. The value at time t only depends on the time left, so the horizon is T - t.
_TRANSIENT, _TRANSIENT_GRID = PARAMETER_SETS["nu_0.2_rho_1"]
TRANSIENT_TIMES = {0.0: "nu_0.2_rho_1", 1.0: "nu_0.2_rho_1_t1", 2.0: "nu_0.2_rho_1_t2", 3.0: "nu_0.2_rho_1_t3",
                   3.5: "nu_0.2_rho_1_t3.5"}
TRANSIENT_LATER = {name: (replace(_TRANSIENT, T=_TRANSIENT.T - t), _TRANSIENT_GRID)
                   for t, name in TRANSIENT_TIMES.items() if t > 0}

CASES = {**PARAMETER_SETS, **TRANSITION_RATES, **TRANSIENT_LATER}

# Initial imbalances for which the problem is solved. With unequal rates, the opposite values are added.
IMBALANCES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0] + [2.5 + 0.5*k for k in range(16)]

# Later times stored for Table 1 (right panel of Figure 5), with the imbalance at that time.
LATER_TIMES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
LATER_IMBALANCES = [4.0, 2.0, 1.0]


@dataclass(frozen=True)
class OrderSizes:
    """Figure 7: mostly transient, square-root impact and larger inventories. The inventory is a state variable."""

    params: dict = field(default_factory=lambda: {c: Params(nu=0.2, rho=1.0, e=2.0, c=c) for c in (0.7, 1.0)})
    d: float = 15.0
    total: float = 6.0                                   # kappa_plus + kappa_minus, node 11 of the grid below
    inventory: np.ndarray = field(default_factory=lambda: 5.0*np.arange(1, 21))
    grid: Grid = Grid(dt=0.02, dq=0.02, dz=0.5, d_min=-30.0, d_max=60.0, n_total=25, total_max=0.1 + 5.9/(11/24)**1.3)


ORDER_SIZES = OrderSizes()
