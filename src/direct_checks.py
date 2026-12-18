"""Section 7.2, agreement between the indirect and the direct method on a set of cases
covering every regime pattern found in Section 7 (ceiling throughout; floor, rising,
ceiling; floor, rising, falling; slack and binding target).
Writes results/direct_checks.csv. Takes a few minutes per case.
"""
from common import RES, bn, write_csv
from model import BASE
from ocp import phase_string, solve_direct, solve_indirect

CASES = [("Table 2 (eta = 0.5)", {}), ("eta = 0.40 (slack target)", {"eta": 0.40}),
         ("eta = 0.55", {"eta": 0.55}), ("gamma = 0.0002", {"gamma": 0.0002}),
         ("alpha = 0.008", {"alpha": 0.008})]


def main():
    rows = []
    for name, kw in CASES:
        p = BASE.with_(**kw)
        s = solve_indirect(p)
        d = solve_direct(p)
        rel = abs(d["J"] - s["J"]) / s["J"] * 100
        rows.append([name, f"{bn(s['J']):.3f}", f"{bn(d['J']):.3f}", f"{rel:.4f}",
                     f"{s['x'][-1]:.2f}", f"{d['xT']:.2f}", phase_string(s, p)])
        print("  ".join(rows[-1]), flush=True)
    write_csv(RES / "direct_checks.csv", ["case", "J_indirect_usd_bn", "J_direct_usd_bn", "rel_diff_pct",
                                          "x_T_indirect", "x_T_direct", "phases_quarters"], rows)


if __name__ == "__main__":
    main()
