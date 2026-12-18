"""Price-dependent Bass diffusion model and the optimal pricing problem (OCP).

Model (Section 3 of the paper):
    x'(t) = exp(-gamma*u(t)) * g(x(t)),   g(x) = (alpha + beta*x/N) * (N - x),   x(0) = x0
Objective (7):
    J(u) = int_0^T (u - C) * exp(-gamma*u) * g(x) dt,   u(t) in [Pmin, Pmax],   x(T) >= N/2
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Params:
    alpha: float = 0.0041   # innovation, per week
    beta: float = 0.09      # imitation, per week
    gamma: float = 0.00042  # price sensitivity, per US$
    N: float = 1840.0       # market potential, million units
    Pmin: float = 900.0     # price floor, US$
    Pmax: float = 1500.0    # price ceiling, US$
    C: float = 600.0        # unit cost, US$
    T: float = 120.0        # horizon, weeks
    x0: float = 10.0        # initial cumulative sales, million units

    def with_(self, **kw):
        return replace(self, **kw)


# Base case, Table 2 of the paper
BASE = Params()
# Counterfactual market of Sections 7.4 to 7.6
COUNTERFACTUAL = BASE.with_(gamma=0.0012, Pmax=1300.0)


def g(x, p):
    return (p.alpha + p.beta * x / p.N) * (p.N - x)


def dg(x, p):
    """g'(x) = (beta - alpha) - 2 beta x / N, eq. (4)."""
    return (p.beta - p.alpha) - 2.0 * p.beta * x / p.N


def closed_form(t, P, p):
    """Cumulative sales at constant price P, eq. (8) (Proposition 2)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    e = K * np.exp(-rho * np.asarray(t, dtype=float))
    return (p.N - p.alpha * p.N / p.beta * e) / (1.0 + e)


def inflection(P, p):
    """Inflection point x* and t* at constant price P, eq. (9)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    return p.N * (p.beta - p.alpha) / (2 * p.beta), np.log(K) / rho


def time_to_target(P, p):
    """T(P), eq. (10): time to reach N/2 at constant price P (Proposition 3)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    return np.log(K * (2 * p.alpha + p.beta) / p.beta) / rho


def switching_rule(lam, p):
    """Optimal price given the costate, eq. (14)."""
    return np.clip(1.0 / p.gamma + p.C - lam, p.Pmin, p.Pmax)
