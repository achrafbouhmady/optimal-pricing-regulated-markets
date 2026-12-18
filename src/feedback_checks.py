"""Section 7.2, agreement between the indirect method (forward-backward sweep) and the
feedback method of Proposition 6 (one scalar equation for the constant Hamiltonian h) on
every case of Section 7. Also checks numerically that the Hamiltonian is constant along the
indirect solution and that u - C + lambda > 0 (Proposition 5).
Writes results/feedback_checks.csv.
"""
import numpy as np

from common import RES, bn, write_csv
from model import BASE, g
from ocp import solve_feedback, solve_indirect

CASES = ([{}] + [{"eta": e} for e in (0.40, 0.45, 0.52, 0.55, 0.57)]
         + [{"gamma": v} for v in (0.0002, 0.0003, 0.0005, 0.00053)]
         + [{"alpha": v} for v in (0.0045, 0.0055, 0.008, 0.010)]
         + [{"beta": v} for v in (0.105, 0.11, 0.14, 0.16)]
         + [{"Pmax": v} for v in (1100.0, 1200.0, 1300.0, 1400.0, 1600.0, 1e6)]
         + [{"eta": 0.40, "Pmax": v} for v in (1100.0, 1200.0, 1300.0, 1400.0, 1600.0, 1e6)])


def main():
    rows, worst = [], 0.0
    for kw in CASES:
        p = BASE.with_(**kw)
        s = solve_indirect(p)
        f = solve_feedback(p)
        H = np.exp(-p.gamma * s["u"]) * g(s["x"], p) * (s["u"] - p.C + s["lam"])
        rel = abs(f["J"] - s["J"]) / s["J"]
        worst = max(worst, rel)
        name = ", ".join(f"{k}={'none' if v == 1e6 else v}" for k, v in kw.items()) or "Table 2"
        rows.append([name, f"{bn(s['J']):.4f}", f"{bn(f['J']):.4f}", f"{rel:.1e}", f"{f['h']:.3f}",
                     f"{(H.max() - H.min()) / H.mean():.1e}", f"{(s['u'] - p.C + s['lam']).min():.1f}"])
        print("  ".join(rows[-1]), flush=True)
    write_csv(RES / "feedback_checks.csv", ["case", "J_indirect_usd_bn", "J_feedback_usd_bn", "rel_diff",
                                            "h", "H_relative_spread_indirect", "min_u_minus_C_plus_lambda"], rows)
    print(f"largest relative difference: {worst:.1e}")


if __name__ == "__main__":
    main()
