"""Section 7.6, the cost of the ceiling (counterfactual market): Figure 4 and Table 5.
Writes figures/fig4_cap.png and results/table5_ceiling.csv.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import BLACK, FIG, GREY, RES, bn, write_csv
from model import COUNTERFACTUAL
from ocp import solve_indirect, switching_times

NO_CAP = 3000.0   # above the static monopoly price 1/gamma + C = 1433, so the ceiling never binds


def phases(s, p):
    t1, t2 = switching_times(s, p)
    txt = f"Pmin to week {t1:.1f}" if t1 is not None else ""
    if t2 is not None:
        txt += f", u# to {t2:.1f}, then Pmax"
    else:
        txt += ", then u#"
    return txt


def main():
    p = COUNTERFACTUAL
    free = solve_indirect(p.with_(Pmax=NO_CAP))
    Jfree = free["J"]
    rows = []
    for cap in (1100, 1200, 1300, 1400):
        q = p.with_(Pmax=float(cap))
        s = solve_indirect(q)
        rows.append([f"{cap}" + (" or more" if cap == 1400 else ""), f"{bn(s['J']):.1f}",
                     f"{(1 - s['J'] / Jfree) * 100:.2f}%", f"{s['x'][-1]:.1f}", phases(s, q)])
    write_csv(RES / "table5_ceiling.csv",
              ["Pmax_usd", "profit_usd_bn", "profit_lost_to_ceiling", "x_T_million_units", "phases"], rows)
    print(f"No ceiling: J = {bn(Jfree):.1f} US$ bn, {phases(free, p.with_(Pmax=NO_CAP))}, "
          f"max price {free['u'].max():.0f}")
    for r in rows:
        print("  ".join(r))

    caps = np.arange(1000, 1451, 25)
    Js = [bn(solve_indirect(p.with_(Pmax=float(c)))["J"]) for c in caps]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(caps, Js, "-o", color=BLACK, ms=4)
    ax.axhline(bn(Jfree), color=GREY, ls=":", label="no ceiling")
    ax.set(xlabel=r"Price ceiling $P_{\max}$ (US$)", ylabel="Optimal profit (US$ billion)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cap.png")


if __name__ == "__main__":
    main()
