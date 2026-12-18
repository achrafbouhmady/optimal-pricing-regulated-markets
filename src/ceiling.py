"""Section 7.7, the cost of the ceiling and of the target: Figure 4 and Table 7.

Optimal profit as a function of the ceiling Pmax, with the target of Table 2 (eta = 0.5)
and with a non-binding target (eta = 0.40), against the profit without a ceiling.
Writes figures/fig4_cap.png, results/table7_ceiling.csv, results/ceiling.txt.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, FIG, GREY, RED, RES, bn, write_csv
from model import BASE
from ocp import phase_string, solve_indirect

NO_CAP = 1e6
CAPS = [1100, 1200, 1300, 1400, 1500, 1600]


def main():
    out, rows = [], []
    for eta in (0.5, 0.4):
        p = BASE.with_(eta=eta)
        free = solve_indirect(p.with_(Pmax=NO_CAP))
        out.append(f"eta = {eta}: no ceiling J = {bn(free['J']):.2f} US$ bn, x(T) = {free['x'][-1]:.1f}, "
                   f"max price {free['u'].max():.0f}, {phase_string(free, p.with_(Pmax=NO_CAP))}")
        for cap in CAPS + [NO_CAP]:
            q = p.with_(Pmax=float(cap))
            s = free if cap == NO_CAP else solve_indirect(q)
            rows.append([f"{eta:.2f}", "none" if cap == NO_CAP else f"{cap}", f"{bn(s['J']):.1f}",
                         f"{(1 - s['J'] / free['J']) * 100:.2f}%", f"{s['x'][-1]:.1f}",
                         "yes" if s.get("binds") else "no", phase_string(s, q)])
    write_csv(RES / "table7_ceiling.csv",
              ["eta", "Pmax_usd", "profit_usd_bn", "profit_lost_to_ceiling", "x_T", "target_binds",
               "phases_quarters"], rows)
    out += ["  ".join(r) for r in rows]

    caps = np.arange(1000, 1801, 50)
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for eta, c, m in ((0.5, BLACK, "o"), (0.4, RED, "s")):
        p = BASE.with_(eta=eta)
        Js = [bn(solve_indirect(p.with_(Pmax=float(cp)))["J"]) for cp in caps]
        ax.plot(caps, Js, "-" + m, color=c, ms=3.5, label=rf"$\eta={eta}$")
        ax.axhline(bn(solve_indirect(p.with_(Pmax=NO_CAP))["J"]), color=c, ls=":", lw=1)
    ax.set(xlabel=r"Price ceiling $P_{\max}$ (US$)", ylabel="Optimal profit (US$ billion)")
    ax.legend(fontsize=8, title="dotted: no ceiling", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cap.png")
    txt = "\n".join(out)
    (RES / "ceiling.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
