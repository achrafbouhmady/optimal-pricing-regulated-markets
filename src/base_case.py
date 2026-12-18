"""Section 7.3, calibrated case (Table 2): Figure 1 and Table 3.

* Feasibility (Proposition 3): T_eta(Pmin), T_eta(Pmax), x(T) at both bounds.
* Solves the OCP by the indirect method (forward-backward sweep with bisection on lambda(T))
  and checks it with the direct method (SLSQP).
* Figure 1: (a) optimal price, (b) costate and the two switching thresholds of (15),
  (c) cumulative sales with the target and the Bass inflection level.
* Table 3: profit and final sales of the optimal policy and of simple benchmark policies,
  computed exactly with the closed form (9) on each constant-price phase.
Writes figures/fig1_base.png, results/table3_policies.csv, results/base_case.txt.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, BLUE, FIG, GREY, RED, RES, bn, write_csv
from model import BASE, best_constant_price, closed_form, target, time_to_target
from ocp import (check_unimodal, feedback_switches, inflection_time, fb_phase_string, solve_direct,
                 solve_feedback,
                 solve_indirect, state_at)


def piecewise_policy(ph, p):
    """ph: list of (price, end_time). Exact profit and x(T) via the closed form (9)."""
    x, t0, J = p.x0, 0.0, 0.0
    for price, t1 in ph:
        x1 = float(closed_form(t1 - t0, price, p.with_(x0=x)))
        J += (price - p.C) * (x1 - x)
        x, t0 = x1, t1
    return J, x


def best_two_phase(first, second, p, grid=np.linspace(0.0, 34.0, 34001)):
    """Best switch time tau for the policy `first` on [0, tau), `second` on [tau, T]
    among those that meet the target."""
    best = None
    for tau in grid[grid <= p.T]:
        J, xT = piecewise_policy([(first, tau), (second, p.T)], p)
        if xT >= target(p) - 1e-9 and (best is None or J > best[1]):
            best = (tau, J, xT)
    return best


def main(direct=True):
    p = BASE
    xI = p.N * (p.beta - p.alpha) / (2 * p.beta)
    out = [f"Static monopoly price 1/gamma + C = {1 / p.gamma + p.C:.1f} US$; "
           f"2/gamma + C = {2 / p.gamma + p.C:.0f}",
           f"Target eta*N = {target(p):.1f}; Bass inflection level x_I = {xI:.1f}",
           f"T(Pmin) = {time_to_target(p.Pmin, p):.2f} q, T(Pmax) = {time_to_target(p.Pmax, p):.2f} q, "
           f"T = {p.T}",
           f"x(T; Pmin) = {float(closed_form(p.T, p.Pmin, p)):.2f}, "
           f"x(T; Pmax) = {float(closed_form(p.T, p.Pmax, p)):.2f}"]
    Pbar = best_constant_price(p)
    out.append(f"Best feasible constant price = {Pbar:.2f} US$")

    s = solve_indirect(p)
    fbs = solve_feedback(p)
    ph = feedback_switches(fbs, p)  # (label, x_start, x_end, t_start, t_end)
    th = inflection_time(s, p)
    out += [f"Indirect method: J = {bn(s['J']):.2f} US$ bn, x(T) = {s['x'][-1]:.2f} "
            f"(target binds: {s['binds']}), lambda(T) = {s['lam'][-1]:.1f}",
            f"  phases: {fb_phase_string(p)}",
            f"  x at end of floor phase = {ph[0][2]:.1f}, x at start of ceiling phase = {ph[-1][1]:.1f}",
            f"Feedback method (Proposition 6): h = {fbs['h']:.3f}, J = {bn(fbs['J']):.4f} US$ bn, "
            f"relative difference to indirect {abs(fbs['J'] - s['J']) / s['J']:.1e}",
            f"  lambda(0) = {s['lam'][0]:.1f}, lambda range [{s['lam'].min():.1f}, {s['lam'].max():.1f}]; "
            f"thresholds 1/g+C-Pmin = {1 / p.gamma + p.C - p.Pmin:.1f}, 1/g+C-Pmax = {1 / p.gamma + p.C - p.Pmax:.1f}",
            f"  sufficiency (16) lambda > C - Pmax = {p.C - p.Pmax:.0f}: {bool(np.all(s['lam'] > p.C - p.Pmax))}",
            f"  inflection crossed at t_hat = {th:.2f} q; unimodality check: {check_unimodal(s, p)}"]
    if direct:
        d = solve_direct(p)
        out.append(f"Direct method: J = {bn(d['J']):.2f} US$ bn, x(T) = {d['xT']:.2f}, "
                   f"relative difference {abs(d['J'] - s['J']) / s['J'] * 100:.4f}%")

    # Table 3
    Jopt = s["J"]
    fc = best_two_phase(p.Pmin, p.Pmax, p)
    cf = best_two_phase(p.Pmax, p.Pmin, p)
    rows = [["Optimal (floor, rising, ceiling)", f"{bn(Jopt):.1f}", f"{s['x'][-1]:.1f}", "yes", "100.0%"]]
    for name, pol in ((f"Best constant price ({Pbar:.0f} US$)", [(Pbar, p.T)]),
                      (f"Pmin until {fc[0]:.2f}, then Pmax", [(p.Pmin, fc[0]), (p.Pmax, p.T)]),
                      (f"Pmax until {cf[0]:.2f}, then Pmin", [(p.Pmax, cf[0]), (p.Pmin, p.T)]),
                      ("Pmin throughout", [(p.Pmin, p.T)]),
                      ("Pmax throughout", [(p.Pmax, p.T)])):
        J, xT = piecewise_policy(pol, p)
        feas = "yes" if xT >= target(p) - 1e-6 else "no"
        rows.append([name, f"{bn(J):.1f}", f"{xT:.1f}", feas, f"{J / Jopt * 100:.1f}%"])
    write_csv(RES / "table3_policies.csv",
              ["policy", "profit_usd_bn", "x_T_million_units", "meets_target", "profit_relative_to_optimum"],
              rows)
    out.append("\nTable 3")
    out += [f"  {r[0]:36s} J = {r[1]:>7s}  x(T) = {r[2]:>7s}  feasible {r[3]:3s}  {r[4]}" for r in rows]

    # Figure 1
    t1, t2 = ph[0][4], ph[-1][3]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].plot(s["t"], s["u"], color=BLACK, lw=1.6)
    ax[0].axhline(p.Pmin, color=BLUE, ls=":", lw=1)
    ax[0].axhline(p.Pmax, color=RED, ls=":", lw=1)
    ax[0].axhline(Pbar, color=GREY, ls="--", lw=1)
    ax[0].text(0.5, Pbar + 15, f"best constant price {Pbar:.0f}", color=GREY, fontsize=8)
    for tau in (t1, t2):
        ax[0].axvline(tau, color=GREY, ls="--", lw=0.8)
    ax[0].set(xlabel="Time (quarters)", ylabel="Price (US$)", title=r"(a) Optimal price $u^*(t)$",
              ylim=(850, 1550))
    ax[1].plot(s["t"], s["lam"], color=BLACK, lw=1.6, label=r"costate $\lambda(t)$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmin, color=BLUE, ls="-.", label=r"$1/\gamma+C-P_{\min}$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmax, color=RED, ls="--", label=r"$1/\gamma+C-P_{\max}$")
    ax[1].set(xlabel="Time (quarters)", ylabel="US$ per unit", title="(b) Costate and thresholds of (15)")
    ax[1].legend(fontsize=8)
    ax[2].plot(s["t"], s["x"], color=BLACK, lw=1.6, label="optimal policy")
    ax[2].plot(s["t"], closed_form(s["t"], p.Pmax, p), color=RED, ls="--", lw=1,
               label=r"$u\equiv P_{\max}$ (infeasible)")
    ax[2].axhline(target(p), color=GREY, ls=":", lw=1.3)
    ax[2].text(0.5, target(p) + 25, r"target $\eta N$", color=GREY, fontsize=8)
    ax[2].axhline(xI, color=GREY, ls="-.", lw=0.8)
    ax[2].text(0.5, xI - 75, r"inflection level $x_I$", color=GREY, fontsize=8)
    ax[2].set(xlabel="Time (quarters)", ylabel="Cumulative sales (million units)",
              title="(c) Cumulative sales")
    ax[2].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_base.png")

    txt = "\n".join(out)
    (RES / "base_case.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-direct", action="store_true", help="skip the direct-method check")
    main(direct=not ap.parse_args().no_direct)
