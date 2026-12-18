"""Checks of the closed form and feasibility results (Section 4 and Section 7.1).

* Proposition 2: closed form (8) vs a high-accuracy ODE solve at P = Pmax, Table 2 values
  (x(60) = 895.6, x(120) = 1752.5), and the inflection point (9) (x* = 878, t* = 59.3).
* The closed form of the earlier version, with rate exp(-gamma P)(beta - alpha), for comparison.
* The expanded equation of the earlier version, x' = r(aN + (b-a)x + (b/N)x^2), which blows up
  in finite time (so it cannot be what the original numerics integrated).
* Proposition 3: T(Pmin) = 47.4 and T(Pmax) = 61.0 weeks (base case); 95.7 and 154.6 weeks
  (counterfactual market).
Writes results/closed_form_checks.txt.
"""
import numpy as np
from scipy.integrate import solve_ivp

from common import RES
from model import BASE, COUNTERFACTUAL, closed_form, inflection, time_to_target

p = BASE
P = p.Pmax
r = np.exp(-p.gamma * P)
ts = np.array([0, 20, 40, 60, 80, 100, 120.0])
ode = solve_ivp(lambda t, x: r * (p.alpha + p.beta * x / p.N) * (p.N - x), (0, p.T), [p.x0],
                t_eval=ts, rtol=1e-12, atol=1e-12).y[0]
cf = closed_form(ts, P, p)


def earlier_closed_form(t):
    a, b, N, x0 = p.alpha, p.beta, p.N, p.x0
    K = 1 / (x0 + a / b * N) - b / (N * (b - a))
    return 1 / (K * np.exp(-r * (b - a) * t) + b / (N * (b - a))) - N * a / b


def blowup_time():
    f = lambda t, x: r * (p.alpha * p.N + (p.beta - p.alpha) * x + p.beta / p.N * x * x)
    ev = lambda t, x: x[0] - 1e9
    ev.terminal = True
    s = solve_ivp(f, (0, 1e4), [p.x0], events=ev, rtol=1e-10, atol=1e-10)
    return s.t_events[0][0] if len(s.t_events[0]) else None


xs, tstar = inflection(P, p)
lines = ["Proposition 2, base case (Table 2), constant price Pmax = 1500",
         "  t       ODE        closed form (8)   earlier closed form",
         *[f"  {t:5.0f}  {o:9.2f}  {c:12.2f}   {w:12.2f}" for t, o, c, w in zip(ts, ode, cf, earlier_closed_form(ts))],
         f"  max |ODE - (8)| = {np.max(np.abs(ode - cf)):.2e}",
         f"  inflection point: x* = {xs:.1f}, t* = {tstar:.2f} weeks",
         f"  earlier closed form tends to N(b-2a)/b = {p.N * (p.beta - 2 * p.alpha) / p.beta:.1f} (should be N = {p.N:.0f})",
         f"  earlier expanded equation (+ b x^2/N) blows up at t = {blowup_time():.2f} weeks",
         "",
         "Proposition 3, time to reach N/2 at a constant price",
         f"  base case:       T(Pmin) = {time_to_target(p.Pmin, p):.1f}, T(Pmax) = {time_to_target(p.Pmax, p):.1f} weeks",
         f"  counterfactual:  T(Pmin) = {time_to_target(COUNTERFACTUAL.Pmin, COUNTERFACTUAL):.1f}, "
         f"T(Pmax) = {time_to_target(COUNTERFACTUAL.Pmax, COUNTERFACTUAL):.1f} weeks"]
txt = "\n".join(lines)
(RES / "closed_form_checks.txt").write_text(txt + "\n")
print(txt)
