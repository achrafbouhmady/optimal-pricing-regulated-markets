"""Section 7.4, counterfactual market (gamma = 0.0012, Pmax = 1300): Figure 2.

Three-phase penetration policy: floor, rising interior price u# = 1/gamma + C - lambda,
ceiling; the sales target x(T) >= N/2 binds and lambda(T) > 0 is found by bisection.
Writes figures/fig2_scenarioB.png and results/counterfactual.txt.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, BLUE, FIG, GREY, RED, RES, bn
from model import COUNTERFACTUAL
from ocp import solve_direct, solve_indirect, state_at, switching_times


def main(direct=True):
    p = COUNTERFACTUAL
    s = solve_indirect(p)
    t1, t2 = switching_times(s, p)
    out = [f"Static monopoly price 1/gamma + C = {1 / p.gamma + p.C:.0f} US$; 2/gamma + C = {2 / p.gamma + p.C:.0f}",
           f"Indirect method: J = {bn(s['J']):.1f} US$ bn, x(T) = {s['x'][-1]:.1f} (target binds: {s['binds']})",
           f"  tau1 (leaves floor) = {t1:.1f} weeks, x(tau1) = {state_at(s, t1):.1f}",
           f"  tau2 (reaches ceiling) = {t2:.1f} weeks, x(tau2) = {state_at(s, t2):.1f}",
           f"  lambda(0) = {s['lam'][0]:.1f}, lambda(T) = {s['lam'][-1]:.1f}, "
           f"lambda range [{s['lam'].min():.1f}, {s['lam'].max():.1f}]",
           f"  thresholds: 1/gamma+C-Pmin = {1 / p.gamma + p.C - p.Pmin:.0f}, "
           f"1/gamma+C-Pmax = {1 / p.gamma + p.C - p.Pmax:.0f}; "
           f"condition (15) lambda > C - Pmax = {p.C - p.Pmax:.0f}: {bool(np.all(s['lam'] > p.C - p.Pmax))}"]
    if direct:
        d = solve_direct(p)
        out.append(f"Direct method: J = {bn(d['J']):.1f} US$ bn, x(T) = {d['xT']:.1f}, "
                   f"relative difference {abs(d['J'] - s['J']) / s['J'] * 100:.4f}%")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].plot(s["t"], s["u"], color=BLACK, lw=1.6)
    for y, c in ((p.Pmin, BLUE), (p.Pmax, RED)):
        ax[0].axhline(y, color=c, ls=":", lw=1)
    for tau in (t1, t2):
        ax[0].axvline(tau, color=GREY, ls="--", lw=0.8)
    ax[0].set(xlabel="Time (weeks)", ylabel="Price (US$)", title="(a) Optimal price $u^*(t)$")
    ax[1].plot(s["t"], s["lam"], color=BLACK, lw=1.6, label=r"costate $\lambda(t)$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmax, color=RED, ls="--", label=r"$1/\gamma+C-P_{\max}$")
    ax[1].axhline(1 / p.gamma + p.C - p.Pmin, color=BLUE, ls="-.", label=r"$1/\gamma+C-P_{\min}$")
    ax[1].set(xlabel="Time (weeks)", ylabel="Costate (US$ per unit)", title="(b) Costate")
    ax[1].legend(fontsize=8)
    ax[2].plot(s["t"], s["x"], color=BLACK, lw=1.6)
    ax[2].axhline(p.N / 2, color=GREY, ls=":", lw=1.3)
    ax[2].text(2, p.N / 2 + 15, "target $N/2$", color=GREY, fontsize=9)
    ax[2].set(xlabel="Time (weeks)", ylabel="Cumulative sales (million units)",
              title="(c) Cumulative sales")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_scenarioB.png")

    txt = "\n".join(out)
    (RES / "counterfactual.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-direct", action="store_true", help="skip the direct-method check")
    main(direct=not ap.parse_args().no_direct)
