# Optimal dynamic pricing under price bounds and penetration constraints: code and data

Code and data for the paper

> A. Bouhmady, N. Raissi and M. Serhani. *Optimal Dynamic Pricing under Price Bounds and
> Market Penetration Constraints: A Bass Diffusion Approach.* arXiv:2612.34464 [math.OC], 2026.
> <https://arxiv.org/abs/2612.34464>

The paper studies a firm that sets the price of a new product inside a band
\[P_min, P_max\] when demand follows a price-dependent Bass diffusion,

    x'(t) = exp(-gamma u(t)) (alpha + beta x/N) (N - x),     x(0) = x0,

and maximises life-cycle profit `J = ∫ (u - C) x'(t) dt` subject to the penetration target
`x(T) >= eta N`. Its main structural result is that the optimal price is unimodal: it is
nondecreasing until cumulative sales reach the Bass inflection level
`x_I = N (beta - alpha) / (2 beta)` and nonincreasing afterwards. This repository reproduces
the estimation of the diffusion parameters on Apple iPhone sales and every numerical result
of Section 7, all from the single parameter set of Table 2.

## Quick start

Python 3.10 or later.

```bash
pip install -r requirements.txt
cd src
python run_all.py            # every figure and table, about 10 minutes
python run_all.py --direct   # also the direct-method checks of Section 7.2 (about 15 more minutes)
```

Each script can also be run on its own from `src/`. Outputs go to `figures/` and `results/`,
which are committed so the numbers can be checked without running anything.

## What each script reproduces

| Script | Paper | Output |
|---|---|---|
| `prepare_data.py` | Section 7.1, data | `data/iphone_quarterly_clean.csv` |
| `estimate_bass.py` | Section 7.1, estimation (alpha, beta, N, seasonal factors, fit statistics; gamma fixed, free and zero) | `results/estimates.json`, `results/estimation_summary.txt` |
| `plot_fit.py` | Section 7.1, Fig. 1 (fitted versus actual sales) | `figures/fig_fit_iphone.png`, `results/iphone_quarterly_fit.csv` |
| `check_closed_form.py` | Proposition 2 (closed form (9) against an ODE solve, inflection point) and Proposition 3 (T_eta(Pmin) = 30.71, T_eta(Pmax) = 39.51 quarters) | `results/closed_form_checks.txt` |
| `base_case.py` | Section 7.3: feasibility, best constant price (1142.61 US$), optimal policy, Fig. 2 and Table 3 | `figures/fig1_base.png`, `results/table3_policies.csv`, `results/base_case.txt` |
| `target_eta.py` | Section 7.4: penetration target eta, Fig. 3 and Table 4 | `figures/fig2_target.png`, `results/table4_target.csv`, `results/target_eta.txt` |
| `gamma_sensitivity.py` | Section 7.5: price coefficient gamma and the feasibility threshold, Table 5 | `results/table5_gamma.csv`, `results/gamma_sensitivity.txt` |
| `sensitivity.py` | Section 7.6: alpha and beta, Fig. 4 and Table 6 | `figures/fig3_switch.png`, `results/table6_diffusion.csv` |
| `ceiling.py` | Section 7.7: cost of the ceiling and of the target, Fig. 5 and Table 7 | `figures/fig4_cap.png`, `results/table7_ceiling.csv`, `results/ceiling.txt` |
| `direct_checks.py` | Section 7.2: indirect versus direct method on five cases | `results/direct_checks.csv` |
| `feedback_checks.py` | Section 7.2: indirect versus feedback method (Proposition 6) on all 30 cases, constant Hamiltonian (Proposition 5) | `results/feedback_checks.csv` |
| `model.py`, `ocp.py`, `common.py` | Model, closed forms, solvers, regime and unimodality checks | |

## Numerical methods (Section 7.2)

- **Indirect method** (`ocp.solve_indirect`). Forward-backward sweep on the conditions of
  Theorem 1: the state is integrated forward with RK4, the adjoint equation (13) backward
  with Heun's method, on 1200 steps (dt = 0.028 quarter); the price is updated by the
  switching rule (15) with relaxation 0.5 until the largest change is below 1e-7 US$. When
  x(T) < eta N, lambda(T) > 0 is found by bisection (60 steps) so that x(T) = eta N.
- **Direct method** (`ocp.solve_direct`). Piecewise-constant price on 120 intervals, RK4 with
  10 steps per interval, SLSQP with the target as an inequality constraint, from three
  starting points (u = Pmin, u = Pmax, midpoint). The largest relative difference in profit
  between the two methods over the five cases of `direct_checks.py` is 0.0003%.
- **Feedback method** (`ocp.solve_feedback`). By Propositions 5 and 6 the Hamiltonian is a
  constant h > 0 and the optimal price is u*(x) = Proj[(1/gamma) ln(g(x)/(gamma h))]; h solves
  one scalar equation (Brent's method). Agrees with the indirect method to within 3e-8 on
  all 30 cases of Section 7.
- Regime boundaries (floor, rising, ceiling, falling) and switching times come from the
  feedback solution (`ocp.feedback_switches`); `ocp.check_unimodal` checks Theorem 3 on every
  indirect solution.

## Parameters (Table 2, `model.BASE`)

alpha = 0.00624, beta = 0.121 per quarter, N = 2271 million units (estimated);
gamma = 0.00042 per US$ (calibrated); C = 400 US$; Pmin = 900, Pmax = 1500 US$;
T = 34 quarters (Q2 2010 to Q3 2018); x0 = 51.24 million units; eta = 0.5 (target 1135.5
million units). Every other case in Section 7 changes one parameter of `BASE` with
`BASE.with_(...)`. Profits are in US$ million in the code and reported in US$ billion.

## Data sources

- Apple Inc., Forms 10-Q and 10-K, SEC EDGAR (CIK 0000320193):
  <https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193>
- Compiled series: *Apple iPhone Sales by Year and Quarter*,
  <https://datahub.io/core/apple-iphone-sales> (source repository
  <https://github.com/datasets/apple-iphone-sales>). Copies of the files used are in
  `data/raw/`; see [`data/README.md`](data/README.md) for the cleaning steps and license.

## Data availability

All code and data needed to reproduce the results of the paper are in this repository.
The iPhone sales data come from Apple Inc.'s Forms 10-Q and 10-K filed with the U.S.
Securities and Exchange Commission (EDGAR, CIK 0000320193), as compiled at
<https://datahub.io/core/apple-iphone-sales>.

## How to cite

Please cite the paper (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{bouhmady2026optimal,
  title         = {Optimal Dynamic Pricing under Price Bounds and Market Penetration
                   Constraints: A Bass Diffusion Approach},
  author        = {Bouhmady, Achraf and Raissi, Nadia and Serhani, Mustapha},
  year          = {2026},
  eprint        = {2612.34464},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  doi           = {10.48550/arXiv.2612.34464},
  url           = {https://arxiv.org/abs/2612.34464}
}
```

## License

Code: MIT (see `LICENSE`). Data: public domain factual figures from SEC filings (see
`data/README.md`).
