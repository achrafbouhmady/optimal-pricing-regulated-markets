"""Section 7.6, sensitivity of the optimal policy to the diffusion coefficients alpha and
beta (calibrated market, Table 2): Figure 3 and Table 6.

The switching times are read from the computed optimal price path: tau1 is the end of the
floor phase, tau2 the start of the ceiling phase (if any). These are numerical
observations for the tested values, not general results.
Writes figures/fig3_switch.png and results/table6_diffusion.csv.
"""
import argparse

import matplotlib.pyplot as plt

from common import BLACK, FIG, RED, RES, bn, write_csv
from model import BASE, closed_form, target, time_to_target
from ocp import (check_unimodal, fb_phase_string, feedback_switches, solve_direct, solve_feedback,
                 solve_indirect)

ALPHAS = [0.0045, 0.0055, 0.00624, 0.008, 0.010]
BETAS = [0.105, 0.11, 0.121, 0.14, 0.16]


def case(p):
    if closed_form(p.T, p.Pmin, p) < target(p):
        return None
    s = solve_indirect(p)
    ph = feedback_switches(solve_feedback(p), p)
    tau1, x1 = (ph[0][4], ph[0][2]) if ph[0][0] == "floor" else (0.0, p.x0)
    ceil = [t0 for n, a, b, t0, t1 in ph if n == "ceiling"]
    tau2 = ceil[0] if ceil else None
    return dict(s=s, tau1=tau1, tau2=tau2, x1=x1, xT=s["x"][-1], binds=s["binds"],
                J=s["J"], phases=fb_phase_string(p), uni=check_unimodal(s, p))


def main(direct=False):
    p = BASE
    ra = {a: case(p.with_(alpha=a)) for a in ALPHAS}
    rb = {b: case(p.with_(beta=b)) for b in BETAS}
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    rows = []
    for name, res in (("alpha", ra), ("beta", rb)):
        for v, r in res.items():
            if name == "beta" and v == p.beta:
                continue  # reference case already listed under alpha
            q = p.with_(**{name: v})
            label = f"{name}={v}" + (" (reference)" if (name, v) == ("alpha", p.alpha) else "")
            if r is None:
                rows.append([label, f"{time_to_target(q.Pmin, q):.1f}", "infeasible", "", "", "", "", "", ""])
                continue
            row = [label, f"{time_to_target(q.Pmin, q):.1f}", fmt(r["tau1"]), fmt(r["tau2"]),
                   f"{r['x1']:.1f}", f"{r['xT']:.1f}" + (" (binds)" if r["binds"] else ""),
                   f"{bn(r['J']):.1f}", r["phases"], str(r["uni"])]
            if direct:
                d = solve_direct(q)
                row.append(f"{abs(d['J'] - r['J']) / r['J'] * 100:.4f}")
            rows.append(row)
    header = ["case", "T_eta(Pmin)", "tau1_quarters", "tau2_quarters", "x_tau1", "x_T", "profit_usd_bn",
              "phases_quarters", "unimodal_check"]
    if direct:
        header.append("direct_vs_indirect_rel_diff_pct")
    write_csv(RES / "table6_diffusion.csv", header, rows)
    for r in rows:
        print("  ".join(r))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (res, lab) in enumerate(((ra, r"Innovation coefficient $\alpha$"),
                                    (rb, r"Imitation coefficient $\beta$"))):
        xs = [v for v in res if res[v] is not None]
        ax[k].plot(xs, [res[v]["tau1"] for v in xs], "-o", color=BLACK,
                   label=r"$\tau_1$: price leaves $P_{\min}$")
        x2 = [v for v in xs if res[v]["tau2"] is not None]
        ax[k].plot(x2, [res[v]["tau2"] for v in x2], "--s", color=RED,
                   label=r"$\tau_2$: price reaches $P_{\max}$")
        ax[k].set(xlabel=lab, ylabel="Switching time (quarters)")
        ax[k].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_switch.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true", help="also solve each case with the direct method")
    main(direct=ap.parse_args().direct)
