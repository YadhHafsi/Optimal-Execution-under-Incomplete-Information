"""Parameters and closed-form functions of the model (Section 6 and Table 1 of the paper).

There are two regimes with reversed intensities, kappa^{2,+} = kappa^{1,-} and kappa^{2,-} = kappa^{1,+}, so the state is
    x                        inventory
    d                        price deviation
    kappa_plus, kappa_minus  buy and sell intensities of regime 1
    mu                       filter probability of regime 1
"""
from dataclasses import dataclass
from math import gamma

import numpy as np


@dataclass(frozen=True)
class Params:
    """Model parameters. The default values are those of Table 1."""

    T: float = 4.0           # horizon
    rho: float = 0.1         # decay rate of the price deviation
    c: float = 1.0           # order book density f(y) = c y^(e-1)
    e: float = 3.0
    c0: float = 0.1          # fixed cost of a trade
    nu: float = 0.8          # permanent share of the price impact
    lam_inf: float = 1.0     # baseline intensity
    beta: float = 0.5        # decay rate of the intensities
    eta: float = 0.05        # exponent of the excitation kernel
    zeta: float = 0.05       # rate of the exponential order volumes
    alpha: float = 0.2       # size of the excitation
    psi12: float = 0.2       # transition rate from regime 1 to regime 2
    psi21: float = 0.2       # transition rate from regime 2 to regime 1

    # ----- hidden Markov chain
    @property
    def symmetric(self):
        """With equal rates, U(kappa_minus, kappa_plus, mu) = U(kappa_plus, kappa_minus, 1 - mu)."""
        return self.psi12 == self.psi21

    @property
    def switch_rate(self):
        """Between two orders the filter returns to mu_bar at this rate."""
        return self.psi12 + self.psi21

    @property
    def mu_bar(self):
        """Stationary probability of regime 1 (1/2 by convention if the regime never changes)."""
        return self.psi21/self.switch_rate if self.switch_rate > 0 else 0.5

    # ----- price impact and reward
    def Q(self, v):
        """Price impact of an order of volume v: Q(v) = (e v / c)^(1/e)."""
        return (self.e*np.asarray(v)/self.c)**(1/self.e)

    def cost(self, x):
        """Impact cost of a trade: int_0^{Q(x)} y f(y) dy = c' x^((e+1)/e)."""
        c_prime = self.c/(self.e + 1)*(self.e/self.c)**((self.e + 1)/self.e)
        return c_prime*np.asarray(x)**((self.e + 1)/self.e)

    def C(self, p, x):
        """Reward of a trade x > 0 sold at the price p, without the positive part: C(p, x) = p x - c' x^((e+1)/e) - c0."""
        return p*x - self.cost(x) - self.c0

    @property
    def mean_impact(self):
        """E[Q(V)] for an exponential volume V."""
        return (self.e/(self.c*self.zeta))**(1/self.e)*gamma(1 + 1/self.e)

    # ----- order flow
    def kick(self, v):
        """Jump of each intensity at an order of volume v: alpha (zeta v)^eta / Gamma(1 + eta)."""
        return self.alpha*(self.zeta*np.asarray(v))**self.eta/gamma(1 + self.eta)

    def volume_quadrature(self, n):
        """Volumes v_j and weights w_j such that E[g(V)] ~ sum_j w_j g(v_j).

        Gauss-Legendre rule in y = Q(v), truncated at zeta v = 16; the weights are normalised to sum to one.
        """
        y_max = self.Q(16.0/self.zeta)
        nodes, weights = np.polynomial.legendre.leggauss(n)
        y = 0.5*y_max*(nodes + 1)
        v = self.c*y**self.e/self.e
        w = weights*np.exp(-self.zeta*v)*y**(self.e - 1)
        return v, w/w.sum()
