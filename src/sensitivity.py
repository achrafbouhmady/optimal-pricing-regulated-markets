"""Section 7.5, sensitivity of the switching times to alpha and beta (counterfactual
market): Figure 3 and Table 4.
Writes figures/fig3_switch.png and results/table4_sensitivity.csv.
"""
import argparse

import matplotlib.pyplot as plt

from common import BLACK, FIG, RED, RES, bn, write_csv
from model import COUNTERFACTUAL
from ocp import solve_direct, solve_indirect, state_at, switching_times

ALPHAS = [0.002, 0.0041, 0.006, 0.008, 0.010]
BETAS = [0.08, 0.09, 0.12, 0.15, 0.18]


def case(p):
    s = solve_indirect(p)
    t1, t2 = switching_times(s, p)
    return dict(tau1=t1, tau2=t2, x1=state_at(s, t1) if t1 is not None else None,
                xT=s["x"][-1], binds=s["binds"], J=s["J"])


def main(direct=False):
    p = COUNTERFACTUAL
    ra = {a: case(p.with_(alpha=a)) for a in ALPHAS}
    rb = {b: case(p.with_(beta=b)) for b in BETAS}

    rows = []
    fmt = lambda v: "not reached" if v is None else f"{v:.1f}"
    for name, res in (("alpha", ra), ("beta", rb)):
        for v, r in res.items():
            if name == "beta" and v == 0.09:
                continue  # reference case already listed under alpha
            label = f"{name}={v}" + (" (reference)" if (name, v) == ("alpha", 0.0041) else "")
            row = [label, fmt(r["tau1"]), fmt(r["tau2"]), fmt(r["x1"]),
                   f"{r['xT']:.1f}" + (" (binds)" if r["binds"] else ""), f"{bn(r['J']):.1f}"]
            if direct:
                d = solve_direct(p.with_(**{name: v}))
                row.append(f"{abs(d['J'] - r['J']) / r['J'] * 100:.4f}")
            rows.append(row)
    header = ["case", "tau1_weeks", "tau2_weeks", "x1_million_units", "x_T_million_units", "profit_usd_bn"]
    if direct:
        header.append("direct_vs_indirect_rel_diff_pct")
    write_csv(RES / "table4_sensitivity.csv", header, rows)
    for r in rows:
        print("  ".join(f"{c:>16s}" for c in r))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (res, lab) in enumerate(((ra, r"Innovation coefficient $\alpha$"),
                                    (rb, r"Imitation coefficient $\beta$"))):
        xs = list(res)
        ax[k].plot(xs, [res[v]["tau1"] for v in xs], "-o", color=BLACK,
                   label=r"$\tau_1$: price leaves $P_{\min}$")
        x2 = [v for v in xs if res[v]["tau2"] is not None]
        ax[k].plot(x2, [res[v]["tau2"] for v in x2], "--s", color=RED,
                   label=r"$\tau_2$: price reaches $P_{\max}$")
        ax[k].set(xlabel=lab, ylabel="Switching time (weeks)")
        ax[k].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_switch.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true",
                    help="also solve each case with the direct method (slow, ~2 min per case)")
    main(direct=ap.parse_args().direct)
