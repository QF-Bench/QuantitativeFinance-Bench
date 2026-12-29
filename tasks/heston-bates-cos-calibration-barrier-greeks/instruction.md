# Bates (1996) COS Surface Calibration, No-Arbitrage Audit, and Barrier Option Greeks

You are a quantitative analyst on an Equity Exotic Derivatives Desk. Model Risk Management (MRM) has flagged the legacy pricing and risk script `/app/data/bates_desk_audit.py` on valuation date **`2024-03-28`** for multiple critical defects across market-data ingestion, Fourier characteristic-function pricing, short-dated skew calibration, barrier Monte Carlo discretization, and second-order Greeks.

Your task is to build and execute a clean, deterministic quantitative pipeline that reads all inputs from `/app/data/` (respecting `DATA_DIR` / `OUTPUT_DIR` overrides if set, defaulting to `/app/data` and `/app/output`) and writes five validated deliverables to `/app/output/`:
1. `/app/output/calibration_report.json`
2. `/app/output/surface_fit.csv`
3. `/app/output/european_greeks_audit.csv`
4. `/app/output/barrier_pricing.csv`
5. `/app/output/barrier_greeks.csv`

---

## Input Files (`/app/data/`)

- `conventions.json` — exact valuation date, FRED diagnostics parameters, COS truncation/expansion settings, calibration bounds, no-arbitrage grid, Andersen QE Monte Carlo settings, and Greek bump conventions.
- `SP500.csv`, `VIXCLS.csv` — daily FRED time series containing authentic US market-holiday blanks.
- `DGS3MO.csv`, `DGS1.csv`, `DGS2.csv` — daily FRED Constant Maturity Treasury (CMT) yields (in percent, semi-annual bond-equivalent yield).
- `spx_option_surface.csv` — 48 OTM/ATM SPX European option bid/ask price quotes across 4 maturities (`1M = 0.08333333Y`, `3M = 0.25Y`, `6M = 0.5Y`, `1Y = 1.0Y`) and 12 strikes per maturity.
- `barrier_book.json` — 4 barrier contracts (`DOC_6M_DAILY`, `DIC_6M_DAILY`, `DOC_1Y_WEEKLY`, `UOC_1Y_DAILY`) and 8 European audit options.
- `bates_desk_audit.py` — legacy desk script showing the target output schema (contains intentional modeling and convention bugs that you must identify and fix).

---

## Required Methodology

### Stage 1: Real FRED Market Diagnostics & Continuous CMT Curve
1. Load `SP500.csv` and `VIXCLS.csv`, coerce numeric columns, drop missing/blank rows **without forward-filling**, filter to `observation_date <= "2024-03-28"`, and perform an **inner join** on `observation_date` sorted ascending.
2. On the trailing `252` daily log-returns $\Delta \ln S_t$:
   - Compute annualized realized volatility $\sqrt{252}\,s_{\text{sample}}$ (`ddof=1`).
   - Compute unbiased sample skewness (`scipy.stats.skew(..., bias=False)`) and unbiased Fisher excess kurtosis (`scipy.stats.kurtosis(..., fisher=True, bias=False)`).
   - Extract `spot_spx` ($S_0$), `vix_pct` ($\text{VIX}_0$), and `vix_minus_rv_vol_pts = vix_pct - 100 * realized_vol_252d`.
3. From `DGS3MO.csv` (`0.25Y`), `DGS1.csv` (`1Y`), and `DGS2.csv` (`2Y`) on `2024-03-28`, convert each semi-annual bond-equivalent yield $y_{\%}$ to a continuously compounded zero rate:
   $$r_{\text{cc}} = 2 \ln\!\left(1 + \frac{y_{\%}}{200}\right).$$
   Interpolate $r(T)$ piecewise-linearly in $T$ with flat extrapolation outside `[0.25, 2.0]` (so `1M` uses the `0.25Y` rate). Use constant continuous dividend yield $q = 0.014$ from `conventions.json`.

### Stage 2: Analytical Bates (1996) COS Calibration, Pure-Heston Benchmark & No-Arbitrage Audit
1. For each of the 48 options in `spx_option_surface.csv`, invert Black–Scholes mid, bid, and ask implied volatilities (`market_mid_usd = 0.5 * (bid + ask)`, `iv_spread = max(iv_ask - iv_bid, 1e-6)`).
2. Implement the **Bates (1996)** stochastic-volatility jump-diffusion characteristic function for log-return $\ln(S_T/S_0)$ using the branch-cut-free **Albrecher–Mayer–Schoutens–Tistaert (2007)** Heston formulation plus the exact martingale-compensated Merton log-normal jump factor:
   $$\phi(u; T) = \exp\!\bigl(C_H(u, T) + D_H(u, T) v_0 + \psi_J(u, T)\bigr),$$
   $$\psi_J(u, T) = \lambda_J T \left(e^{iu\mu_J - \frac{1}{2}\sigma_J^2 u^2} - 1\right) - iu \lambda_J \bar{k} T, \qquad \bar{k} = e^{\mu_J + \frac{1}{2}\sigma_J^2} - 1,$$
   with $g = (\xi - d)/(\xi + d)$ and $e^{-dT}$ decay where $\xi = \kappa - i u \rho \sigma_v$ and $d = \sqrt{\xi^2 + \sigma_v^2 (u^2 + iu)}$. Verify the exact martingale condition $\phi(-i; T) = e^{(r - q)T}$.
3. Price European calls and puts via the **Fang–Oosterlee (2008) COS Fourier expansion** using exact Bates cumulants $(c_1, c_2, c_{4,\text{jump}})$ and truncation width $w = L \sqrt{|c_2| + \sqrt{|c_{4,\text{jump}}|}}$ ($L = 12$, $N_{\text{cal}} = 192$ during calibration, $N_{\text{px}} = 256$ for final pricing/audits) on $[x + c_1 - w,\, x + c_1 + w]$ with $x = \ln(S_0/K)$.
4. Calibrate the 8 Bates parameters $(\kappa, \theta, \sigma_v, \rho, v_0, \lambda_J, \mu_J, \sigma_J)$ within `bates_bounds` by inverse-IV-spread-squared weighted nonlinear least squares (`weights = (1/iv_spread^2) / sum(1/iv_spread^2)` on model IV minus market mid IV).
5. Calibrate a nested **pure-Heston benchmark** ($\lambda_J = 0$) within `heston_benchmark_bounds` using the exact same weights and COS engine, and quantify the 1M equal-weighted IV RMSE improvement (`bates_1m_rmse_reduction_ratio = rmse_1m_heston / rmse_1m_bates`).
6. Audit static no-arbitrage across the calibrated Bates surface:
   - Put–call parity error $|(C - P) - (S_0 e^{-qT} - K e^{-rT})|$ at all 48 market strikes.
   - Across `maturities = [0.08333333, 0.25, 0.5, 1.0]` and 21 uniform strikes in `[0.80 S_0, 1.20 S_0]`: strictly positive call prices, strictly decreasing in strike (`monotonic_strike_ok`), and strictly positive discrete butterfly spreads $C(K_{j-1}) - 2 C(K_j) + C(K_{j+1}) > 0$ (`butterfly_convexity_ok`).
   - Calendar spread monotonicity across forward-normalized calls $C(m F(T), T) / (S_0 e^{-qT})$ on `m in [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]` (`calendar_spread_ok`).

### Stage 3: European COS Analytical vs. FD Greeks & Andersen (2008) QE Barrier Pricing
1. For all 8 options in `european_audit_options`, compute:
   - Exact **analytical COS Delta and Gamma** by differentiating the Fourier phase term with respect to $S_0$ ($\partial/\partial S_0 \to (iu)/S_0$, $\partial^2/\partial S_0^2 \to (-u^2 - iu)/S_0^2$), and compare against central finite differences (`dS = $0.01`).
   - Parallel volatility **Vega** (per `+0.01` parallel shift to both $\sqrt{v_0}$ and $\sqrt{\theta}$), **Vanna** ($\partial^2 V / \partial S \partial \sigma_{\text{par}}$, per `$1` spot and `+0.01` vol), **Volga** ($\partial^2 V / \partial \sigma_{\text{par}}^2$, per `0.01^2`), and **Jega** ($\partial V / \partial \lambda_J$, per unit jump intensity) using the central bumps in `conventions.json`.
2. Price all 4 barrier contracts in `barrier_contracts` under the calibrated Bates parameters via **Andersen (2008) Quadratic-Exponential (QE) martingale-corrected variance discretization** ($\psi_c = 1.5, \gamma_1 = \gamma_2 = 0.5$) coupled with **compound Poisson log-normal jumps** (`steps_per_year = 260`, `n_antithetic_pairs = 25000`, `seed = 20240328`):
   - Draw Poisson jump counts via inverse-CDF transformation from pinned uniform variates $U_{\text{jump}}$ (identical across antithetic pairs for smooth CRN Jega).
   - Apply **OLS control-variate variance reduction** on antithetic pair means against the exact COS European vanilla call price for the same maturity and strike:
     $$\hat{V}_{\text{CV}} = \bar{Y} - \hat{\beta}(\bar{V}_{\text{MC}} - V_{\text{COS}}), \qquad \hat{\beta} = \frac{\widehat{\text{Cov}}(Y_{\text{pair}}, V_{\text{pair}})}{\widehat{\text{Var}}(V_{\text{pair}})}.$$
   - Compute both **discrete-monitored** prices (`monitor_every_steps = 1` for daily, `5` for weekly) and **continuous-monitored** prices using the diffusive **Brownian-bridge survival probability** on zero-jump steps ($N_j = 0$):
     $$p_{\text{surv}} = 1 - \exp\!\left(-\frac{2 (\ln S_{t} - \ln B)(\ln S_{t+\Delta t} - \ln B)}{\bar{v}\Delta t}\right)$$
     when both endpoints remain inside the alive domain (with $\bar{v} = \frac{1}{2}(v_t + v_{t+\Delta t})$), and `monitoring_gap_usd = price_discrete_cv_usd - price_continuous_cv_usd`.
   - Enforce **exact In-Out Parity**: for `DOC_6M_DAILY` + `DIC_6M_DAILY`, discrete and continuous prices must sum to `vanilla_cos_usd` to machine precision!

### Stage 4: Common-Random-Number (CRN) Barrier Greeks & In-Out Greek Parity
1. Using the exact same pinned random numbers (`Z_v, Z_s, U_jump, Z_jump`), compute all 6 discrete-CV barrier Greeks for every barrier contract using the bump sizes in `conventions.json` (`barrier_spot_bump_rel = 0.01`, `barrier_vol_parallel_bump = 0.005`, `barrier_lambda_bump = 0.05`):
   - `delta`, `gamma`, `vega_par_usd`, `vanna_usd` (4-point cross-difference), `volga_usd`, and `jega_usd` (with exact same scaling conventions as Stage 3).
2. Verify **exact In-Out Greek Parity**: `DOC_6M_DAILY + DIC_6M_DAILY` Greeks must equal the COS European vanilla call Greeks computed on the identical bump grid across all 6 sensitivities (`in_out_parity_max_greek_rel_error < 1e-10`).

---

## Output Contract (`/app/output/`)

1. **`calibration_report.json`** — exact nested keys matching `/app/data/bates_desk_audit.py`:
   - `valuation_date`
   - `fred_diagnostics`: `n_valid_joint_dates`, `n_return_obs`, `spot_spx`, `vix_pct`, `realized_vol_252d`, `log_return_skew_252d`, `log_return_excess_kurt_252d`, `vix_minus_rv_vol_pts`, `cmt_zero_rates_cc` (`0.25Y`, `1Y`, `2Y`), `dividend_yield`
   - `bates_calibration`: `kappa`, `theta`, `sigma_v`, `rho`, `v0`, `lambda_j`, `mu_j`, `sigma_j`, `feller_lhs_2kt`, `feller_rhs_sv2`, `jump_compensator_kbar`, `weighted_iv_rmse_bps`, `max_abs_iv_error_bps`, `rmse_1m_eq_bps`, `max_martingale_error`, `max_put_call_parity_error`
   - `heston_benchmark`: `kappa`, `theta`, `sigma_v`, `rho`, `v0`, `weighted_iv_rmse_bps`, `rmse_1m_eq_bps`, `bates_1m_rmse_reduction_ratio`
   - `no_arbitrage_audit`: `n_surface_options`, `min_call_price`, `monotonic_strike_ok`, `butterfly_convexity_ok`, `min_butterfly_value`, `calendar_spread_ok`, `min_calendar_spread`, `max_put_call_parity_error`
   - `barrier_book_summary`: `total_discrete_pv_usd`, `total_continuous_pv_usd`, `total_monitoring_gap_usd`, `in_out_parity_price_error_usd`, `in_out_parity_max_greek_rel_error`, `doc_6m_cv_variance_reduction_ratio`
2. **`surface_fit.csv`** — 48 rows preserving input order with columns: `maturity_years,strike,option_type,r_cc,market_mid_usd,market_iv_mid,iv_spread,bates_price_usd,bates_iv,bates_iv_error_bps,heston_iv,heston_iv_error_bps,put_call_parity_error_usd`.
3. **`european_greeks_audit.csv`** — 8 rows matching `european_audit_options` order with columns: `option_id,maturity_years,strike,option_type,cos_price_usd,delta_cos_analytic,delta_cos_fd,delta_analytic_fd_err,gamma_cos_analytic,gamma_cos_fd,gamma_analytic_fd_err,vega_par_usd,vanna_usd,volga_usd,jega_usd`.
4. **`barrier_pricing.csv`** — 4 rows matching `barrier_contracts` order with columns: `trade_id,maturity_years,strike,barrier,direction,knock_type,n_monitoring_dates,vanilla_cos_usd,mc_raw_discrete_usd,mc_raw_se_usd,price_discrete_cv_usd,se_discrete_cv_usd,cv_beta,price_continuous_cv_usd,se_continuous_cv_usd,monitoring_gap_usd`.
5. **`barrier_greeks.csv`** — 4 rows matching `barrier_contracts` order with columns: `trade_id,price_discrete_cv_usd,delta,gamma,vega_par_usd,vanna_usd,volga_usd,jega_usd`.
