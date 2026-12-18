"""Checks of the closed form and feasibility results (Section 4 and Section 7.1).

* Proposition 2: closed form (9) against a high-accuracy ODE solve at P = Pmin and P = Pmax,
  Table 2 values, and the inflection level and time (10).
* Proposition 3: T_eta(Pmin) and T_eta(Pmax) for eta = 0.5, checked against the closed form.
Writes results/closed_form_checks.txt.
"""
import numpy as np
from scipy.integrate import solve_ivp

from common import RES
from model import BASE, closed_form, inflection, target, time_to_target

p = BASE
ts = np.linspace(0.0, p.T, 7)
lines = []
for P in (p.Pmin, p.Pmax):
    r = np.exp(-p.gamma * P)
    ode = solve_ivp(lambda t, x: r * (p.alpha + p.beta * x / p.N) * (p.N - x), (0, p.T), [p.x0],
                    t_eval=ts, rtol=1e-12, atol=1e-12).y[0]
    cf = closed_form(ts, P, p)
    xI, tI = inflection(P, p)
    lines += [f"Proposition 2, Table 2, constant price P = {P:.0f}",
              "  t (quarters)   ODE          closed form (9)",
              *[f"  {t:6.2f}   {o:11.4f}   {c:11.4f}" for t, o, c in zip(ts, ode, cf)],
              f"  max |ODE - (8)| = {np.max(np.abs(ode - cf)):.2e}",
              f"  inflection level x_I = {xI:.1f}, reached at t* = {tI:.2f} quarters", ""]
lines += ["Proposition 3, time to reach eta*N at a constant price (eta = 0.5, target "
          f"{target(p):.0f})",
          f"  T(Pmin) = {time_to_target(p.Pmin, p):.3f}, T(Pmax) = {time_to_target(p.Pmax, p):.3f} quarters, "
          f"T = {p.T}",
          f"  check: x(T(Pmin); Pmin) = {float(closed_form(time_to_target(p.Pmin, p), p.Pmin, p)):.4f}, "
          f"x(T(Pmax); Pmax) = {float(closed_form(time_to_target(p.Pmax, p), p.Pmax, p)):.4f}"]
txt = "\n".join(lines)
(RES / "closed_form_checks.txt").write_text(txt + "\n")
print(txt)
