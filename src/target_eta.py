"""Section 7.4, the penetration target x(T) >= eta*N: Table 4 and Figure 2.

For each eta: feasibility (Proposition 3), optimal policy, terminal costate, regimes,
peak and final price, the best feasible constant price and the gain of the optimal policy
over it. Also the largest feasible eta, x(T; Pmin)/N, and the profit-maximising policy
without a target (eta below x(T) of that policy).
Writes figures/fig2_target.png, results/table4_target.csv, results/target_eta.txt.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, BLUE, FIG, GREY, RED, RES, bn, write_csv
from model import BASE, best_constant_price, closed_form, time_to_target
from ocp import check_unimodal, inflection_time, fb_phase_string, solve_indirect

ETAS = [0.40, 0.45, 0.50, 0.52, 0.55, 0.57]
COLORS = {0.40: GREY, 0.45: BLUE, 0.50: BLACK, 0.55: RED, 0.57: "#9467bd"}


def main():
    p = BASE
    eta_max = float(closed_form(p.T, p.Pmin, p)) / p.N
    free = solve_indirect(p.with_(eta=0.0))
    out = [f"Largest feasible eta = x(T; Pmin)/N = {eta_max:.4f}",
           f"Without a target (eta = 0): J = {bn(free['J']):.2f} US$ bn, x(T) = {free['x'][-1]:.1f} "
           f"(= {free['x'][-1] / p.N:.3f} N), {fb_phase_string(p.with_(eta=0.0))}"]
    rows, sols = [], {}
    for eta in ETAS:
        q = p.with_(eta=eta)
        s = solve_indirect(q)
        sols[eta] = s
        Pbar = best_constant_price(q)
        Jc = (Pbar - q.C) * (float(closed_form(q.T, Pbar, q)) - q.x0)
        th = inflection_time(s, q)
        rows.append([f"{eta:.2f}", f"{time_to_target(q.Pmin, q):.1f}", f"{time_to_target(q.Pmax, q):.1f}",
                     f"{bn(s['J']):.1f}", f"{(1 - s['J'] / free['J']) * 100:.1f}%", f"{s['x'][-1]:.1f}",
                     f"{s['lam'][-1]:.1f}", fb_phase_string(q), f"{s['u'].max():.1f}", f"{s['u'][-1]:.2f}",
                     f"{Pbar:.0f}", f"{(s['J'] / Jc - 1) * 100:.1f}%",
                     "-" if th is None else f"{th:.1f}", str(check_unimodal(s, q))])
    header = ["eta", "T_eta(Pmin)", "T_eta(Pmax)", "profit_usd_bn", "profit_cost_of_target", "x_T",
              "lambda_T", "phases_quarters", "peak_price", "final_price", "best_constant_price",
              "gain_over_constant", "t_hat", "unimodal_check"]
    write_csv(RES / "table4_target.csv", header, rows)
    out += ["  ".join(header)] + ["  ".join(r) for r in rows]

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for eta, c in COLORS.items():
        s = sols[eta]
        ax[0].plot(s["t"], s["u"], color=c, lw=1.5, label=rf"$\eta={eta:.2f}$")
        ax[1].plot(s["t"], s["x"], color=c, lw=1.5)
        th = inflection_time(s, p.with_(eta=eta))
        if th is not None:
            ax[0].plot([th], [np.interp(th, s["t"], s["u"])], "o", color=c, ms=4)
    xI = p.N * (p.beta - p.alpha) / (2 * p.beta)
    ax[1].axhline(xI, color=GREY, ls="-.", lw=0.8)
    ax[1].text(0.5, xI + 20, r"inflection level $x_I$", color=GREY, fontsize=8)
    ax[0].set(xlabel="Time (quarters)", ylabel="Price (US$)", title=r"(a) Optimal price for several $\eta$")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].set(xlabel="Time (quarters)", ylabel="Cumulative sales (million units)",
              title="(b) Cumulative sales")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_target.png")
    txt = "\n".join(out)
    (RES / "target_eta.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
