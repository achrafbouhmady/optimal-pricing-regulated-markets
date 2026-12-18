# Optimal pricing in regulated markets: code and data

Code and data for the paper

> A. Bouhmady, Raissi and Serhani. *An Optimal Control Approach to Pricing Strategy in
> Regulated Markets.* Submitted to OPSEARCH.

The paper studies a firm that sets the price of a new product inside a regulated band
\[P_min, P_max\] when demand follows a price-dependent Bass diffusion,

    x'(t) = exp(-gamma u(t)) (alpha + beta x/N) (N - x),     x(0) = x0,

and maximises life-cycle profit `J = ∫ (u - C) x'(t) dt` subject to the sales target
`x(T) >= N/2`. This repository reproduces the estimation of the diffusion parameters on
Apple iPhone sales and every numerical result of Section 7.

## Quick start

Python 3.10 or later.

```bash
pip install -r requirements.txt
cd src
python run_all.py            # every figure and table, about 3 minutes
python run_all.py --direct   # also re-solve every case with the direct method (about 25 minutes)
```

Each script can also be run on its own from `src/`. Outputs go to `figures/` and `results/`,
which are committed so the numbers can be checked without running anything.

## What each script reproduces

| Script | Paper | Output |
|---|---|---|
| `prepare_data.py` | Section 7.1, data | `data/iphone_quarterly_clean.csv` |
| `estimate_bass.py` | Section 7.1, estimation and Table 2 (alpha, beta, N, seasonal factors, fit statistics) | `results/estimates.json`, `results/estimation_summary.txt` |
| `plot_fit.py` | Section 7.1, fitted versus actual sales figure | `figures/fig_fit_iphone.png`, `results/iphone_quarterly_fit.csv` |
| `check_closed_form.py` | Proposition 2 (closed form (8), x(60) = 895.6, inflection point), Proposition 3 (T(Pmin), T(Pmax)), and the checks on the earlier, sign-error version of the closed form | `results/closed_form_checks.txt` |
| `base_case.py` | Section 7.3: Figure 1, Table 3, profits with alpha = 0.009 or beta = 0.18 | `figures/fig1_base.png`, `results/table3_policies.csv`, `results/base_case.txt` |
| `counterfactual.py` | Section 7.4: Figure 2, switching times, costate, profit | `figures/fig2_scenarioB.png`, `results/counterfactual.txt` |
| `sensitivity.py` | Section 7.5: Figure 3 and Table 4 | `figures/fig3_switch.png`, `results/table4_sensitivity.csv` |
| `ceiling.py` | Section 7.6: Figure 4 and Table 5 | `figures/fig4_cap.png`, `results/table5_ceiling.csv` |
| `model.py`, `ocp.py`, `common.py` | Model, closed forms, solvers and shared settings used by the scripts above | |

## Numerical methods (Section 7.2)

- **Indirect method** (`ocp.solve_indirect`). Forward-backward sweep on the conditions of
  Theorem 1: the state is integrated forward with RK4, the adjoint equation (12) backward
  with Heun's method, on 1200 steps (dt = 0.1 week); the price is updated by the switching
  rule (14) with relaxation 0.5 until the largest change is below 1e-7 US$. When x(T) < N/2,
  lambda(T) > 0 is found by bisection (60 steps) so that x(T) = N/2, as (13) requires.
- **Direct method** (`ocp.solve_direct`). Piecewise-constant price on 120 intervals, RK4 with
  10 steps per interval, SLSQP with the target as an inequality constraint, from three
  starting points (u = Pmin, u = Pmax, midpoint).
- Switching times are read from the costate: tau1 is when lambda falls through
  1/gamma + C - Pmin and tau2 when it falls through 1/gamma + C - Pmax, located by linear
  interpolation on the grid.
- Every solution is checked against the sufficiency condition (15) of Theorem 2.

## Parameters

Base case (Table 2, `model.BASE`): alpha = 0.0041, beta = 0.09 per week, gamma = 0.00042
per US$, N = 1840 million units, Pmin = 900, Pmax = 1500, C = 600 US$, T = 120 weeks,
x0 = 10 million units. The counterfactual market of Sections 7.4 to 7.6
(`model.COUNTERFACTUAL`) has gamma = 0.0012 and Pmax = 1300, everything else unchanged.
Profits are in US$ million in the code and reported in US$ billion.

## Data sources

- Apple Inc., Forms 10-Q and 10-K, SEC EDGAR (CIK 0000320193):
  <https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193>
- Compiled series: *Apple iPhone Sales by Year and Quarter*,
  <https://datahub.io/core/apple-iphone-sales> (source repository
  <https://github.com/datasets/apple-iphone-sales>). Copies of the files used are in
  `data/raw/`; see [`data/README.md`](data/README.md) for the cleaning steps and license.

## How to cite

See [`CITATION.cff`](CITATION.cff). Please cite the paper; a DOI will be added here on
publication.

## License

Code: MIT (see `LICENSE`). Data: public domain factual figures from SEC filings (see
`data/README.md`).
