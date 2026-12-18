"""Numerical solution of the optimal pricing problem (Section 7.2 of the paper).

Two independent methods:
  * indirect: forward-backward sweep on the conditions of Theorem 1, with bisection on
    lambda(T) when the sales target x(T) >= eta*N binds;
  * direct: piecewise-constant price, RK4 state integration, SLSQP with the target as a
    constraint, from three starting points.
"""
import numpy as np
from scipy.optimize import minimize

from model import g, dg, switching_rule, target


# ---------------------------------------------------------------- simulation helpers
def simulate(u, p, n=None):
    """Integrate x' = exp(-gamma u) g(x) with RK4 on a uniform grid.

    u: array of prices at the n+1 grid nodes (linear in between), or a scalar.
    Returns (t, x, J) with J the profit in US$ million.
    """
    if np.isscalar(u):
        n = n or 1200
        u = np.full(n + 1, float(u))
    n = len(u) - 1
    dt = p.T / n
    t = np.linspace(0.0, p.T, n + 1)
    x = np.empty(n + 1)
    x[0] = p.x0
    J = 0.0

    def f(xx, uu):
        return np.exp(-p.gamma * uu) * g(xx, p)

    def prof(xx, uu):
        return (uu - p.C) * np.exp(-p.gamma * uu) * g(xx, p)

    for k in range(n):
        u0, u1 = u[k], u[k + 1]
        um = 0.5 * (u0 + u1)
        k1 = f(x[k], u0)
        k2 = f(x[k] + dt / 2 * k1, um)
        k3 = f(x[k] + dt / 2 * k2, um)
        k4 = f(x[k] + dt * k3, u1)
        x[k + 1] = x[k] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # profit with the same RK4 stages (Simpson-type quadrature)
        J += dt / 6 * (prof(x[k], u0) + 2 * prof(x[k] + dt / 2 * k1, um)
                       + 2 * prof(x[k] + dt / 2 * k2, um) + prof(x[k] + dt * k3, u1))
    return t, x, J


def costate(u, x, lamT, p):
    """Integrate the adjoint equation (13) backward with Heun's method (second order)."""
    n = len(u) - 1
    dt = p.T / n
    lam = np.empty(n + 1)
    lam[-1] = lamT

    def rhs(l, xx, uu):
        return -np.exp(-p.gamma * uu) * (uu - p.C + l) * dg(xx, p)

    for k in range(n, 0, -1):
        s1 = rhs(lam[k], x[k], u[k])
        lp = lam[k] - dt * s1
        s2 = rhs(lp, x[k - 1], u[k - 1])
        lam[k - 1] = lam[k] - dt / 2 * (s1 + s2)
    return lam


# ---------------------------------------------------------------- indirect method
def sweep(p, lamT=0.0, n=1200, relax=0.5, tol=1e-7, maxit=2000, u_init=None):
    """Forward-backward sweep for a fixed terminal costate lambda(T)."""
    u = np.full(n + 1, p.Pmax) if u_init is None else u_init.copy()
    for it in range(1, maxit + 1):
        t, x, _ = simulate(u, p)
        lam = costate(u, x, lamT, p)
        u_new = relax * switching_rule(lam, p) + (1 - relax) * u
        if np.max(np.abs(u_new - u)) < tol:
            u = u_new
            break
        u = u_new
    t, x, J = simulate(u, p)
    lam = costate(u, x, lamT, p)
    return dict(t=t, u=u, x=x, lam=lam, J=J, iterations=it)


def solve_indirect(p, n=1200, bisect_steps=60):
    """Indirect method. Solves with lambda(T)=0; if x(T) < eta*N, finds lambda(T) > 0 by
    bisection so that x(T) = eta*N (transversality condition (14))."""
    sol = sweep(p, 0.0, n)
    tgt = target(p)
    if sol["x"][-1] >= tgt:
        sol["binds"] = False
        return sol
    lo, hi = 0.0, 1.0 / p.gamma + p.C - p.Pmin + 1.0
    # make sure hi is large enough (u = Pmin everywhere is feasible when T >= T(Pmin))
    while sweep(p, hi, n)["x"][-1] < tgt:
        hi *= 2
    u_warm = sol["u"]
    for _ in range(bisect_steps):
        mid = 0.5 * (lo + hi)
        s = sweep(p, mid, n, u_init=u_warm)
        u_warm = s["u"]
        if s["x"][-1] < tgt:
            lo = mid
        else:
            hi = mid
    sol = sweep(p, hi, n, u_init=u_warm)
    sol["binds"] = True
    return sol


# ---------------------------------------------------------------- direct method
def _run_batch(V, p, sub):
    """Profit and x(T) for a batch of piecewise-constant price vectors V (rows)."""
    V = np.atleast_2d(V)
    m = V.shape[1]
    dt = p.T / (m * sub)
    x = np.full(V.shape[0], p.x0)
    J = np.zeros(V.shape[0])
    for j in range(m):
        uu = V[:, j]
        q = np.exp(-p.gamma * uu)
        for _ in range(sub):
            k1 = q * g(x, p)
            k2 = q * g(x + dt / 2 * k1, p)
            k3 = q * g(x + dt / 2 * k2, p)
            k4 = q * g(x + dt * k3, p)
            inc = dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            J += (uu - p.C) * inc
            x += inc
    return J, x


def solve_direct(p, m=120, sub=10, h=1e-3):
    """Direct method: price piecewise constant on m intervals, RK4 with `sub` steps per
    interval, SLSQP with x(T) >= eta*N as a constraint, from three starting points
    (u = Pmin, u = Pmax, midpoint). Gradients by central differences. Returns the best run."""
    scale = 1e5
    cache = {}

    def evalgrad(v):
        key = v.tobytes()
        if key not in cache:
            E = np.eye(m) * h
            V = np.vstack([v, v + E, v - E])
            J, xT = _run_batch(V, p, sub)
            cache.clear()
            cache[key] = (J[0], xT[0], (J[1:m + 1] - J[m + 1:]) / (2 * h),
                          (xT[1:m + 1] - xT[m + 1:]) / (2 * h))
        return cache[key]

    cons = [{"type": "ineq",
             "fun": lambda v: (evalgrad(v)[1] - target(p)) / p.N,
             "jac": lambda v: evalgrad(v)[3] / p.N}]
    best = None
    for v0 in (p.Pmin, p.Pmax, 0.5 * (p.Pmin + p.Pmax)):
        r = minimize(lambda v: -evalgrad(v)[0] / scale, np.full(m, v0),
                     jac=lambda v: -evalgrad(v)[2] / scale,
                     bounds=[(p.Pmin, p.Pmax)] * m, constraints=cons, method="SLSQP",
                     options={"maxiter": 1000, "ftol": 1e-14})
        if best is None or r.fun < best.fun:
            best = r
    J, xT = _run_batch(best.x, p, sub)
    return dict(u=best.x, J=float(J[0]), xT=float(xT[0]),
                t=(np.arange(m) + 0.5) * p.T / m, success=bool(best.success))


# ---------------------------------------------------------------- reading a solution
def phases(sol, p, eps=1e-6):
    """Split an optimal price path into its regimes (Theorem 1 / Theorem 3).

    Returns a list of (label, start, end) with label 'floor', 'rising', 'ceiling' or
    'falling'. Boundaries are located on the grid (resolution T/n)."""
    t, u = sol["t"], sol["u"]
    lab = np.where(u <= p.Pmin + eps, "floor", np.where(u >= p.Pmax - eps, "ceiling", "interior"))
    segs, start = [], 0
    for k in range(1, len(u) + 1):
        if k == len(u) or lab[k] != lab[start]:
            name = str(lab[start])
            if name == "interior":
                # an interior arc rises up to its peak and falls after it (Theorem 3)
                j = start + int(np.argmax(u[start:k]))
                if u[j] > u[start] + eps:
                    segs.append(("rising", float(t[start]), float(t[j])))
                if u[j] > u[k - 1] + eps:
                    segs.append(("falling", float(t[j]), float(t[k - 1])))
                if u[j] <= u[start] + eps and u[j] <= u[k - 1] + eps:
                    segs.append(("rising", float(t[start]), float(t[k - 1])))
            else:
                segs.append((name, float(t[start]), float(t[k - 1])))
            start = k
    # merge boundaries: phase j ends where phase j+1 starts
    return [(n, a, segs[j + 1][1] if j + 1 < len(segs) else b) for j, (n, a, b) in enumerate(segs)]


def phase_string(sol, p, unit="q"):
    names = {"floor": "Pmin", "rising": "rising", "ceiling": "Pmax", "falling": "falling"}
    parts = [f"{names[n]} {a:.1f}-{b:.1f}" for n, a, b in phases(sol, p)]
    return "; ".join(parts)


def inflection_time(sol, p):
    """Time at which the optimal sales path crosses the Bass inflection level
    x_I = N (beta - alpha) / (2 beta) (t_hat of Theorem 3); None if it does not."""
    xI = p.N * (p.beta - p.alpha) / (2 * p.beta)
    x, t = sol["x"], sol["t"]
    if x[0] >= xI:
        return 0.0
    k = np.where(x >= xI)[0]
    if len(k) == 0:
        return None
    k = k[0]
    return float(t[k - 1] + (t[k] - t[k - 1]) * (xI - x[k - 1]) / (x[k] - x[k - 1]))


def check_unimodal(sol, p, tol=1e-6):
    """Numerical check of Theorem 3: u nondecreasing before t_hat, nonincreasing after."""
    th = inflection_time(sol, p)
    th = p.T if th is None else th
    t, u = sol["t"], sol["u"]
    du = np.diff(u)
    before, after = t[1:] <= th, t[:-1] >= th   # the grid step containing t_hat is not tested
    return bool(np.all(du[before] >= -tol) and np.all(du[after] <= tol))


def switching_times(sol, p):
    """Switching times read from the costate, as in Theorem 1 (eq. (15)).

    tau1: last time lambda is at or above 1/gamma + C - Pmin (the price leaves the floor);
    tau2: first time lambda is at or below 1/gamma + C - Pmax (the price reaches the
    ceiling). Crossings are located by linear interpolation of lambda on the grid.
    Returns None for a switch that does not happen.
    """
    t, lam = sol["t"], sol["lam"]
    th_floor = 1.0 / p.gamma + p.C - p.Pmin
    th_ceil = 1.0 / p.gamma + p.C - p.Pmax

    def crossing(level, from_above):
        d = lam - level
        idx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0] if from_above else \
            np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
        if len(idx) == 0:
            return None
        k = idx[0]
        return t[k] + (t[k + 1] - t[k]) * d[k] / (d[k] - d[k + 1])

    tau1 = crossing(th_floor, True) if lam[0] > th_floor else None
    if lam[0] <= th_ceil:
        tau2 = 0.0
    else:
        tau2 = crossing(th_ceil, True)
    return tau1, tau2


def state_at(sol, tau):
    return float(np.interp(tau, sol["t"], sol["x"]))


# ---------------------------------------------------------------- feedback (Hamiltonian) method
def feedback_price(x, h, p):
    """Optimal price as a function of cumulative sales (Proposition 6):
    u*(x) = Proj_[Pmin, Pmax] [ (1/gamma) ln( g(x) / (gamma h) ) ], h the constant Hamiltonian."""
    return np.clip(np.log(g(x, p) / (p.gamma * h)) / p.gamma, p.Pmin, p.Pmax)


def _grid(a, b, n=20001):
    return np.linspace(a, b, n)


def _time_to(xT, h, p, n=20001):
    """Time needed to go from x0 to xT under the feedback price: int e^{gamma u}/g dx."""
    xs = _grid(p.x0, xT, n)
    f = np.exp(p.gamma * feedback_price(xs, h, p)) / g(xs, p)
    return float(np.sum((f[1:] + f[:-1]) * np.diff(xs)) / 2)


def _x_at(h, p):
    """Cumulative sales reached at T under the feedback price with constant h."""
    from scipy.optimize import brentq
    hi = p.N - 1e-9 * p.N
    if _time_to(p.x0 + 1e-9, h, p) >= p.T:
        return p.x0
    if _time_to(hi, h, p) <= p.T:
        return hi
    return brentq(lambda xT: _time_to(xT, h, p) - p.T, p.x0 + 1e-9, hi, xtol=1e-10)


def solve_feedback(p):
    """Third, independent method: solve (OCP) through the feedback form of Proposition 6.

    Slack target: h = e^{-gamma uT} g(x(T)) (uT - C) with uT = Proj(1/gamma + C) (lambda(T) = 0).
    Binding target: h solves T = int_{x0}^{eta N} e^{gamma u*(x)} / g(x) dx.
    Returns h, x(T), profit J = int (u*(x) - C) dx and whether the target binds."""
    from scipy.optimize import brentq
    from model import target
    uT = float(np.clip(1.0 / p.gamma + p.C, p.Pmin, p.Pmax))
    xs = _grid(p.x0, p.N * 0.999999, 2001)
    Pcap = min(p.Pmax, p.Pmin + 30.0 / p.gamma)  # no-ceiling cases
    hmin = float(np.exp(-p.gamma * Pcap) * g(p.x0, p) / p.gamma) * 1e-3
    hmax = float(np.exp(-p.gamma * p.Pmin) * g(xs, p).max() / p.gamma) * 10

    def F(lh):
        h = np.exp(lh)
        return h - np.exp(-p.gamma * uT) * g(_x_at(h, p), p) * (uT - p.C)

    lh = brentq(F, np.log(hmin), np.log(hmax), xtol=1e-13)
    h, binds = float(np.exp(lh)), False
    xT = _x_at(h, p)
    if xT < target(p):
        binds = True
        lh = brentq(lambda l: _time_to(target(p), np.exp(l), p) - p.T, np.log(hmin), np.log(hmax), xtol=1e-13)
        h, xT = float(np.exp(lh)), target(p)
    xg = _grid(p.x0, xT, 200001)
    f = feedback_price(xg, h, p) - p.C
    J = float(np.sum((f[1:] + f[:-1]) * np.diff(xg)) / 2)
    return dict(h=h, xT=xT, J=J, binds=binds)


def feedback_switches(f, p):
    """Regime boundaries of the feedback solution (Corollary 2), in closed form.

    The price leaves the floor where g(x) = gamma h e^{gamma Pmin} and reaches the ceiling
    where g(x) = gamma h e^{gamma Pmax}; each level is crossed once below and once above the
    inflection level x_I. Returns a list of (label, x_start, x_end, t_start, t_end)."""
    h, xT = f["h"], f["xT"]
    xI = p.N * (p.beta - p.alpha) / (2 * p.beta)

    def roots(c):
        # g(x) = c  <=>  (beta/N) x^2 - (beta - alpha) x + (c - alpha N) = 0
        a, b, cc = p.beta / p.N, -(p.beta - p.alpha), c - p.alpha * p.N
        d = b * b - 4 * a * cc
        if d < 0:
            return []
        r = sorted([(-b - np.sqrt(d)) / (2 * a), (-b + np.sqrt(d)) / (2 * a)])
        return [x for x in r if p.x0 < x < xT]

    pts = sorted(set([p.x0, xT] + roots(p.gamma * h * np.exp(p.gamma * p.Pmin))
                     + roots(p.gamma * h * np.exp(p.gamma * p.Pmax))
                     + ([xI] if p.x0 < xI < xT else [])))
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        um = float(feedback_price(0.5 * (a + b), h, p))
        if um <= p.Pmin + 1e-9:
            lab = "floor"
        elif um >= p.Pmax - 1e-9:
            lab = "ceiling"
        else:
            lab = "rising" if 0.5 * (a + b) < xI else "falling"
        if segs and segs[-1][0] == lab:
            segs[-1] = (lab, segs[-1][1], b)
        else:
            segs.append((lab, a, b))
    return [(lab, a, b, _time_to(a, h, p) if a > p.x0 else 0.0, _time_to(b, h, p))
            for lab, a, b in segs]


def fb_phase_string(p):
    """Regimes with boundary times (quarters) from the feedback solution, e.g.
    'Pmin 0.00-15.93; rising 15.93-23.98; Pmax 23.98-34.00'."""
    names = {"floor": "Pmin", "rising": "rising", "ceiling": "Pmax", "falling": "falling"}
    f = solve_feedback(p)
    return "; ".join(f"{names[l]} {t0:.2f}-{t1:.2f}" for l, a, b, t0, t1 in feedback_switches(f, p))
