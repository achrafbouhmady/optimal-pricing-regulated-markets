"""Price-dependent Bass diffusion model and the optimal pricing problem (OCP).

Model (Section 3 of the paper):
    x'(t) = exp(-gamma*u(t)) * g(x(t)),   g(x) = (alpha + beta*x/N) * (N - x),   x(0) = x0
Objective (8):
    J(u) = int_0^T (u - C) * exp(-gamma*u) * g(x) dt,   u(t) in [Pmin, Pmax],   x(T) >= eta*N

Time is measured in quarters. The base case is the iPhone calibration of Table 2 (Section 7.1).
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Params:
    alpha: float = 0.00624  # innovation, per quarter
    beta: float = 0.121     # imitation, per quarter
    gamma: float = 0.00042  # price sensitivity, per US$
    N: float = 2271.0       # market potential, million units
    Pmin: float = 900.0     # price floor, US$
    Pmax: float = 1500.0    # price ceiling, US$
    C: float = 400.0        # unit cost, US$
    T: float = 34.0         # horizon, quarters (Q2 2010 to Q3 2018)
    x0: float = 51.24       # cumulative sales before Q2 2010, million units
    eta: float = 0.5        # terminal penetration target x(T) >= eta*N

    def with_(self, **kw):
        return replace(self, **kw)


# Base case, Table 2 of the paper
BASE = Params()


def g(x, p):
    return (p.alpha + p.beta * x / p.N) * (p.N - x)


def dg(x, p):
    """g'(x) = (beta - alpha) - 2 beta x / N, eq. (4)."""
    return (p.beta - p.alpha) - 2.0 * p.beta * x / p.N


def closed_form(t, P, p):
    """Cumulative sales at constant price P, eq. (9) (Proposition 2)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    e = K * np.exp(-rho * np.asarray(t, dtype=float))
    return (p.N - p.alpha * p.N / p.beta * e) / (1.0 + e)


def inflection(P, p):
    """Inflection point x* and t* at constant price P, eq. (10)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    return p.N * (p.beta - p.alpha) / (2 * p.beta), np.log(K) / rho


def target(p):
    """Terminal sales target eta*N, constraint (7)."""
    return p.eta * p.N


def time_to_target(P, p):
    """T_eta(P), eq. (11): time to reach eta*N at constant price P (Proposition 3)."""
    rho = np.exp(-p.gamma * P) * (p.alpha + p.beta)
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    return np.log(K * (p.alpha + p.eta * p.beta) / (p.beta * (1.0 - p.eta))) / rho


def best_constant_price(p, tol=1e-9):
    """Highest constant price P in [Pmin, Pmax] with x(T; P) >= eta*N (None if infeasible).

    x(T; P) decreases in P, so this is the root of x(T; P) = eta*N, found by bisection;
    if the ceiling itself is feasible it is Pmax."""
    tgt = target(p)
    if closed_form(p.T, p.Pmax, p) >= tgt:
        return p.Pmax
    if closed_form(p.T, p.Pmin, p) < tgt:
        return None
    lo, hi = p.Pmin, p.Pmax
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if closed_form(p.T, mid, p) >= tgt:
            lo = mid
        else:
            hi = mid
    return lo


def switching_rule(lam, p):
    """Optimal price given the costate, eq. (15)."""
    return np.clip(1.0 / p.gamma + p.C - lam, p.Pmin, p.Pmax)
