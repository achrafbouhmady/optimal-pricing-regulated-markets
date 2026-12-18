"""Section 7.5, sensitivity to the price coefficient gamma: Table 5.

gamma is not identified by the iPhone data (Section 7.1), so the optimal policy is
recomputed over a range of values. For each gamma: implied price elasticity at the observed
prices and on the band, static monopoly price, feasibility, optimal profit and regimes, the
best feasible constant price, and whether the ceiling binds throughout (Corollary 1).
The feasibility threshold gamma_bar (largest gamma with T_eta(Pmin) <= T) is in closed form.
Writes results/table5_gamma.csv and results/gamma_sensitivity.txt.
"""
import numpy as np

from common import RES, bn, write_csv
from model import BASE, best_constant_price, closed_form, target, time_to_target
from ocp import check_unimodal, fb_phase_string, solve_indirect

GAMMAS = [0.0002, 0.0003, 0.00042, 0.0005, 0.00053]
ASP = (561.06, 796.42)  # observed average selling prices, Section 7.1


def gamma_bar(p):
    K = (p.N - p.x0) / (p.x0 + p.alpha * p.N / p.beta)
    L = np.log(K * (p.alpha + p.eta * p.beta) / (p.beta * (1 - p.eta)))
    return -np.log(L / ((p.alpha + p.beta) * p.T)) / p.Pmin


def main():
    p = BASE
    gb = gamma_bar(p)
    out = [f"Feasibility threshold gamma_bar = {gb:.6f} per US$ "
           f"(elasticity at Pmin = {-gb * p.Pmin:.3f}); check T(Pmin) at gamma_bar = "
           f"{time_to_target(p.Pmin, p.with_(gamma=gb)):.4f}"]
    rows = []
    for gm in GAMMAS:
        q = p.with_(gamma=gm)
        el = f"[{-gm * ASP[1]:.2f}, {-gm * ASP[0]:.2f}]"
        elb = f"[{-gm * q.Pmax:.2f}, {-gm * q.Pmin:.2f}]"
        if closed_form(q.T, q.Pmin, q) < target(q):
            rows.append([f"{gm:.5f}", el, elb, f"{1 / gm + q.C:.0f}", f"{time_to_target(q.Pmin, q):.1f}",
                         f"{time_to_target(q.Pmax, q):.1f}", "infeasible", "", "", "", "", "", ""])
            continue
        s = solve_indirect(q)
        Pbar = best_constant_price(q)
        Jc = (Pbar - q.C) * (float(closed_form(q.T, Pbar, q)) - q.x0)
        rows.append([f"{gm:.5f}", el, elb, f"{1 / gm + q.C:.0f}", f"{time_to_target(q.Pmin, q):.1f}",
                     f"{time_to_target(q.Pmax, q):.1f}", f"{bn(s['J']):.1f}", f"{s['x'][-1]:.1f}",
                     "yes" if s["binds"] else "no", fb_phase_string(q), f"{Pbar:.0f}",
                     f"{max(s['J'] / Jc - 1, 0.0) * 100:.2f}%", str(check_unimodal(s, q))])
    header = ["gamma", "elasticity_at_observed_ASP", "elasticity_on_band", "static_price",
              "T_eta(Pmin)", "T_eta(Pmax)", "profit_usd_bn", "x_T", "target_binds", "phases_quarters",
              "best_constant_price", "gain_over_constant", "unimodal_check"]
    write_csv(RES / "table5_gamma.csv", header, rows)
    out += ["  ".join(header)] + ["  ".join(r) for r in rows]
    txt = "\n".join(out)
    (RES / "gamma_sensitivity.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
