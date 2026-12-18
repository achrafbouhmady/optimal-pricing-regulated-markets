"""Section 7.3, base case (Table 2): Figure 1 and Table 3.

* Solves the OCP by the indirect method (forward-backward sweep) and checks it with the
  direct method (SLSQP).
* Figure 1: (a) cumulative sales under the optimal policy with the inflection point;
  (b) costate and the two switching thresholds of (14).
* Table 3: profit and final sales of four price policies, computed exactly with the
  closed form (8) on each constant-price phase.
* Profit when alpha = 0.009 or beta = 0.18 (text of Section 7.3).
Writes figures/fig1_base.png, results/table3_policies.csv, results/base_case.txt.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, BLUE, FIG, GREY, RED, RES, bn, write_csv
from model import BASE, closed_form, inflection
from ocp import solve_direct, solve_indirect


def piecewise_policy(phases, p):
    """phases: list of (price, end_time). Exact profit and x(T) via the closed form."""
    x, t0, J = p.x0, 0.0, 0.0
    for price, t1 in phases:
        x1 = float(closed_form(t1 - t0, price, p.with_(x0=x)))
        J += (price - p.C) * (x1 - x)
        x, t0 = x1, t1
    return J, x


def main(direct=True):
    p = BASE
    sol = solve_indirect(p)
    out = [f"Indirect method: J = {bn(sol['J']):.1f} US$ bn, x(T) = {sol['x'][-1]:.1f}, "
           f"price in [{sol['u'].min():.1f}, {sol['u'].max():.1f}], {sol['iterations']} sweeps",
           f"  costate range [{sol['lam'].min():.1f}, {sol['lam'].max():.1f}]; "
           f"threshold 1/gamma + C - Pmax = {1 / p.gamma + p.C - p.Pmax:.0f}; "
           f"sufficiency bound C - Pmax = {p.C - p.Pmax:.0f}; "
           f"condition (15) holds: {bool(np.all(sol['lam'] > p.C - p.Pmax))}"]
    if direct:
        d = solve_direct(p)
        out.append(f"Direct method:   J = {bn(d['J']):.1f} US$ bn, x(T) = {d['xT']:.1f}, "
                   f"price in [{d['u'].min():.1f}, {d['u'].max():.1f}], "
                   f"relative difference {abs(d['J'] - sol['J']) / sol['J'] * 100:.4f}%")

    # Table 3
    Jopt = sol["J"]
    policies = [("Pmax throughout (optimal)", [(p.Pmax, p.T)]),
                ("Pmin until week 20, then Pmax", [(p.Pmin, 20), (p.Pmax, p.T)]),
                ("Pmax until week 60, then Pmin", [(p.Pmax, 60), (p.Pmin, p.T)]),
                ("Pmin throughout", [(p.Pmin, p.T)])]
    rows = []
    for name, ph in policies:
        J, xT = piecewise_policy(ph, p)
        rows.append([name, f"{bn(J):.1f}", f"{xT:.1f}", f"{J / Jopt * 100:.1f}%"])
    write_csv(RES / "table3_policies.csv",
              ["policy", "profit_usd_bn", "x_T_million_units", "profit_relative_to_optimum"], rows)
    out.append("\nTable 3")
    out += [f"  {r[0]:32s} J = {r[1]:>7s}  x(T) = {r[2]:>7s}  {r[3]}" for r in rows]

    # higher diffusion coefficients
    for kw in ({"alpha": 0.009}, {"beta": 0.18}):
        q = p.with_(**kw)
        s = solve_indirect(q)
        k, v = next(iter(kw.items()))
        out.append(f"{k} = {v}: J = {bn(s['J']):.1f} US$ bn ({(s['J'] / Jopt - 1) * 100:+.1f}%), "
                   f"price in [{s['u'].min():.0f}, {s['u'].max():.0f}]")

    # Figure 1
    xs, ts = inflection(p.Pmax, p)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(sol["t"], sol["x"], color=BLACK, lw=1.6)
    ax[0].axhline(p.N / 2, color=GREY, ls=":", lw=1.3)
    ax[0].text(2, p.N / 2 + 20, "sales target $N/2$", color=GREY, fontsize=9)
    ax[0].plot([ts], [xs], "o", color=BLACK, ms=5)
    ax[0].annotate(f"inflection point\n($x^*$={xs:.0f}, $t^*$={ts:.1f})", xy=(ts, xs),
                   xytext=(ts + 8, xs - 420), fontsize=9, arrowprops=dict(arrowstyle="->"))
    ax[0].set(xlabel="Time (weeks)", ylabel="Cumulative sales $x(t)$ (million units)",
              title=r"(a) Cumulative sales under $u^*\equiv P_{\max}$")
    ax[1].plot(sol["t"], sol["lam"], color=BLACK, lw=1.6, label=r"costate $\lambda(t)$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmax, color=RED, ls="--", label=r"$1/\gamma+C-P_{\max}$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmin, color=BLUE, ls="-.", label=r"$1/\gamma+C-P_{\min}$")
    ax[1].set(xlabel="Time (weeks)", ylabel="Costate (US$ per unit)",
              title="(b) Costate and switching thresholds")
    ax[1].legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_base.png")

    txt = "\n".join(out)
    (RES / "base_case.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-direct", action="store_true", help="skip the direct-method check")
    main(direct=not ap.parse_args().no_direct)
