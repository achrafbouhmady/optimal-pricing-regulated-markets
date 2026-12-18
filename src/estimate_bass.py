"""Estimate the price-dependent Bass model on Apple iPhone quarterly sales (Section 7.1).

Data: data/iphone_quarterly_clean.csv (run prepare_data.py first), calendar Q2 2010
(fiscal Q3 2010) to calendar Q3 2018 (fiscal Q4 2018), 34 quarters. Time unit: one quarter.
Price of quarter k: average selling price = iPhone net sales / units.

Model: S_k = s_{q(k)} * dx_k(theta) + e_k, where dx_k is the sales of quarter k given by
integrating x' = exp(-gamma u_k) (alpha + beta x/N)(N - x) over the quarter (RK4, 13 steps),
and s_q are multiplicative seasonal factors normalised to mean one.
Nonlinear least squares (scipy.optimize.least_squares, trust-region reflective) from 27
starting points, bound N >= cumulative sales at the end of the sample. Standard errors
from the Jacobian at the optimum.

Writes results/estimates.json and results/estimation_summary.txt.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
GAMMA_FIXED = 0.00042   # per US$, fixed (gamma is not identified from these data)


def load_data():
    import prepare_data
    rows = list(csv.DictReader(open(ROOT / "data" / "iphone_quarterly_clean.csv")))
    units = np.array([float(r["units_thousands"]) for r in rows]) / 1000.0   # million
    asp = np.array([float(r["asp_usd"]) for r in rows])
    labels = [r["calendar_quarter"] for r in rows]
    fq = np.array([int(r["fiscal_quarter"][1]) - 1 for r in rows])           # 0 = Oct-Dec
    # sample starts at fiscal Q3 2010 (calendar Q2 2010)
    x0 = prepare_data.units_before_fy2010() / 1000.0 + units[0] + units[1]
    return dict(S=units[2:], P=asp[2:], labels=labels[2:], fq=fq[2:], x0=x0)


def simulate_quarters(theta, P, x0, sub=13):
    """Model sales in each quarter, price held at P[k] within quarter k."""
    a, b, g, N = theta
    x = x0
    h = 1.0 / sub
    out = np.empty(len(P))
    for k, price in enumerate(P):
        start = x
        r = np.exp(-g * price)
        f = lambda z: r * (a + b * z / N) * (N - z)
        for _ in range(sub):
            k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
            x += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k] = x - start
    return out


def seasonal(sv):
    s = np.concatenate([[1.0], sv])
    return s / s.mean()


def fit_stats(S, pred):
    e = S - pred
    mse = float(np.mean(e ** 2))
    return dict(MSE=mse, RMSE=float(np.sqrt(mse)),
                R2=float(1 - np.sum(e ** 2) / np.sum((S - S.mean()) ** 2)),
                MAPE_pct=float(np.mean(np.abs(e) / S) * 100))


def estimate(D, gamma=None):
    """gamma=None: gamma estimated jointly; otherwise gamma held at the given value."""
    S, P, fq, x0 = D["S"], D["P"], D["fq"], D["x0"]
    Nmin = x0 + S.sum()

    def unpack(t):
        if gamma is None:
            return (t[0], t[1], t[2], t[3]), t[4:]
        return (t[0], t[1], gamma, t[2]), t[3:]

    def resid(t):
        th, sv = unpack(t)
        return seasonal(sv)[fq] * simulate_quarters(th, P, x0) - S

    best = None
    for a0 in (0.003, 0.01, 0.03):
        for b0 in (0.08, 0.15, 0.3):
            for N0 in (1600, 2200, 3500):
                if gamma is None:
                    t0 = [a0, b0, 0.0003, N0, .7, .7, .7]
                    lb = [1e-6, 1e-6, -0.01, Nmin, .1, .1, .1]
                    ub = [1, 3, 0.01, 1e5, 5, 5, 5]
                else:
                    t0 = [a0, b0, N0, .7, .7, .7]
                    lb = [1e-6, 1e-6, Nmin, .1, .1, .1]
                    ub = [1, 3, 1e5, 5, 5, 5]
                r = least_squares(resid, t0, bounds=(lb, ub))
                if best is None or r.cost < best.cost:
                    best = r
    k = len(best.x)
    s2 = 2 * best.cost / (len(S) - k)
    se = np.sqrt(np.diag(np.linalg.inv(best.jac.T @ best.jac) * s2))
    th, sv = unpack(best.x)
    _, sv_se = unpack(se)
    names = ["alpha", "beta"] + (["gamma"] if gamma is None else []) + ["N"]
    est = dict(alpha=th[0], beta=th[1], gamma=th[2], N=th[3])
    se_d = dict(zip(names, se[:len(names)]))
    pred = resid(best.x) + S
    trend = simulate_quarters(th, P, x0)
    return dict(estimates=est, std_errors=se_d,
                seasonal_factors=dict(zip(["Oct-Dec", "Jan-Mar", "Apr-Jun", "Jul-Sep"],
                                          seasonal(sv).tolist())),
                fit=fit_stats(S, pred), fitted=pred.tolist(), trend=trend.tolist())


if __name__ == "__main__":
    D = load_data()
    runs = {
        "gamma_fixed_0.00042 (Table 2)": estimate(D, GAMMA_FIXED),
        "gamma_free": estimate(D, None),
        "gamma_0 (plain Bass)": estimate(D, 0.0),
    }
    out = dict(sample=f"{D['labels'][0]} to {D['labels'][-1]}", quarters=len(D["S"]),
               x0_million_units=D["x0"], cumulative_sales_end=float(D["x0"] + D["S"].sum()),
               asp_range_usd=[float(D["P"].min()), float(D["P"].max())],
               time_unit="quarter", runs=runs)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "estimates.json", "w"), indent=2)
    lines = [f"Sample {out['sample']} ({out['quarters']} quarters), x0 = {D['x0']:.2f} million, "
             f"ASP {D['P'].min():.0f}-{D['P'].max():.0f} US$"]
    for name, r in runs.items():
        e, s, f = r["estimates"], r["std_errors"], r["fit"]
        lines.append(f"\n[{name}]")
        for k in ("alpha", "beta", "gamma", "N"):
            lines.append(f"  {k:6s} = {e[k]:.6g}" + (f"  (s.e. {s[k]:.3g})" if k in s else "  (fixed)"))
        lines.append("  seasonal factors: " + ", ".join(f"{k} {v:.2f}" for k, v in r["seasonal_factors"].items()))
        lines.append(f"  R2 = {f['R2']:.3f}  MSE = {f['MSE']:.1f}  RMSE = {f['RMSE']:.2f}  MAPE = {f['MAPE_pct']:.1f}%")
    txt = "\n".join(lines)
    open(ROOT / "results" / "estimation_summary.txt", "w").write(txt + "\n")
    print(txt)
