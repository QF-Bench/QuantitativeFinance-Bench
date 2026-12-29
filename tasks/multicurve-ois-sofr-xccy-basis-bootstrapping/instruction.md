# Multi-Curve OIS/SOFR, 3M Forward & Mark-to-Market EUR/USD Cross-Currency Basis Bootstrapping, 45x45 Hedge Neutralization, Gamma & Piterbarg CSA/CTD Convexity

## Background

You are a senior quantitative analyst on a G10 rates and cross-currency (XCCY) swaps desk. Following a quarterly model validation review of the legacy desk script `/app/data/multicurve_desk_audit.py`, Model Risk flagged six material production defects:

1. Holiday-blank forward-filling and biased population variance (`ddof=0`) in FRED historical vol/correlation diagnostics.
2. Unadjusted calendar dates (ignoring ISDA Modified Following weekend rolling) and heuristic `exp(-par * T)` discounting instead of simultaneous global natural cubic-spline multi-curve bootstrapping on $\ln D(t)$.
3. Approximating the USD-collateralized EUR discount curve (`EUR_USD_CSA`) via a flat spread adjustment or constant-notional swap instead of exact Mark-to-Market (MtM) resetting EUR/USD cross-currency basis swap bootstrapping (Fujii–Shimada–Takahashi, 2010).
4. Missing coupled 45-bucket key-rate DV01 (KR01) sensitivities across the 5 market quote curves, missing exact $45\times 45$ market-quote benchmark hedge neutralization, and missing parallel Gamma / Cross-Gamma risk.
5. Ignoring CSA discounting cross-currency sensitivity (where a EUR 3M IRS under a USD CSA inherits USD SOFR OIS, USD 3M IRS, and EUR/USD XCCY basis risk).
6. Omitting cross-currency CSA quanto drift adjustment, Piterbarg dual-currency Cheapest-to-Deliver (CTD) collateral optionality, and USD 3M in-arrears timing convexity.

Your assignment is to build a clean, deterministic, institutional-grade production engine that reads `/app/data/` and writes five validated deliverables to `/app/output/`.

## Input Files in `/app/data/`

- `SOFR.csv`, `ECBDFR.csv`, `DEXUSEU.csv`, `DGS2.csv`, `DGS10.csv`: Official FRED daily historical series through valuation date `2024-03-28`.
- `market_quotes.csv`: 9 pillar tenors (`0.5, 1, 2, 3, 5, 7, 10, 15, 20` years) across 5 market quote instruments:
  - `usd_sofr_ois_pct`: USD SOFR OIS par swap rates (%)
  - `usd_3m_irs_pct`: USD 3M IRS par swap rates (%)
  - `eur_estr_ois_pct`: EUR €STR OIS par swap rates (%)
  - `eur_3m_irs_pct`: EUR 3M Euribor IRS par swap rates (%)
  - `eurusd_xccy_basis_bps`: Mark-to-Market resetting EUR/USD 3M XCCY basis swap quotes (bps added to EUR 3M leg vs flat USD 3M MtM-resetting leg)
- `portfolio_book.json`: 7-trade multi-currency, multi-CSA derivatives book (USD OIS swap, USD 3M IRS, USD 3M/SOFR basis swap, EUR 3M IRS under USD CSA, EUR 3M IRS under EUR CSA, constant-notional EUR/USD 10Y XCCY basis swap, and MtM-resetting EUR/USD 10Y XCCY basis swap).
- `conventions.json`: Complete valuation, schedule, curve, risk, and CSA/CTD convexity configuration.
- `multicurve_desk_audit.py`: Legacy defective script (reference for schema only; do not trust its math).

## Required Methodology & Exact Conventions

### Stage 1: FRED Market Diagnostics
- Parse numeric values (coercing non-numeric blanks to `NaN`), filter each of `SOFR`, `ECBDFR`, `DEXUSEU`, `DGS2`, `DGS10` to `observation_date <= "2024-03-28"` with non-null observations, and take their **inner join** on `observation_date`, sorted chronologically.
- Extract valuation-date spot values on `2024-03-28` (`DEXUSEU` is USD per 1 EUR).
- Using the last `252` consecutive daily differences (`np.diff` on the inner-joined series, sample `ddof=1`, annualized by `sqrt(252)`):
  - `fx_ann_vol_252d`: annualized volatility of daily log-returns of `DEXUSEU`.
  - `dgs2_normal_vol_252d_bps`, `dgs10_normal_vol_252d_bps`: annualized normal volatility of daily yield changes (in bps).
  - `rate_fx_corr_252d`: Pearson correlation between daily changes in `DGS10` and daily log-returns of `DEXUSEU`.

### Stage 2: Simultaneous Global Natural Cubic-Spline Multi-Curve Bootstrapping
- **Date Schedule & Business-Day Rule**: Starting from valuation date `2024-03-28`, generate anniversary dates by adding calendar months (clamping day-of-month to the target month's last calendar day) and applying **ISDA Modified Following (weekends only)**: Saturday rolls +2 days to Monday unless that crosses into the next calendar month (in which case it rolls -1 day to Friday); Sunday rolls +1 day to Monday unless that crosses into the next calendar month (in which case it rolls -2 days to Friday). Apply this rule to every pillar date and every coupon/reset date of every curve and trade.
- **Curve Time Coordinate & Parameterization**: Continuous time coordinate $t = \text{ACT/365F}(\text{val\_date}, d)$. Parameterize each of the 5 curves by a **natural cubic spline** (`bc_type="natural"`) on $\ln D(t)$ anchored at $(0, 0)$ through the 9 pillar times (`0.5Y` through `20Y`), so $D(t) = \exp(s(t))$, continuous zero rate $z(t) = -s(t)/t$, and instantaneous forward rate $f(t) = -s'(t)$.
- **Simultaneous Global Root-Finding**: Solve for all 9 pillar log-discount factors of each curve simultaneously so that all 45 market par instruments reprice to `< 1e-7 bps` residual:
  1. `USD_SOFR_OIS`: Annual fixed leg (`ACT/360`, single 6M period for the `0.5Y` pillar) vs compounded OIS floating leg (telescoping to $1 - D(T)$).
  2. `USD_3M_FWD`: Semi-annual fixed leg (`30/360`) vs quarterly 3M projected floating leg (`ACT/360`), discounted on `USD_SOFR_OIS`.
  3. `EUR_ESTR_OIS`: Annual fixed leg (`ACT/360`, single 6M period for `0.5Y`) vs compounded €STR OIS floating leg.
  4. `EUR_3M_EURIBOR`: Annual fixed leg (`30E/360`, single 6M period for `0.5Y`) vs quarterly 3M Euribor projected floating leg (`ACT/360`), discounted on `EUR_ESTR_OIS`.
  5. `EUR_USD_CSA`: Bootstrapped from the **Mark-to-Market (MtM) resetting quarterly EUR/USD XCCY basis swap** (Fujii–Shimada–Takahashi, 2010), where the EUR leg has constant notional 1 EUR (initial/final notional exchange plus quarterly EUR 3M Euribor + basis spread coupons discounted on `EUR_USD_CSA`) and the USD leg resets its USD notional every quarter to spot FX $S(t_{j-1})$ (paying quarterly USD 3M coupons projected on `USD_3M_FWD` and notional-reset principal adjustments discounted on `USD_SOFR_OIS`, priced under deterministic FX-rate independence).
- **Comparison Audits**:
  - Verify strict positivity of instantaneous forward rates on a dense grid `[0.05, t_20y]` across all 5 curves.
  - Verify Covered Interest Parity (CIP): $F_{\text{FX}}(t) = S_0 \cdot D_{\text{EUR,USD\_CSA}}(t) / D_{\text{USD,SOFR}}(t)$ and swap points in pips $(F_{\text{FX}}(t) - S_0)\times 10^4$.
  - Compute `spline_vs_loglinear_eur_csa_10y_df_diff`: difference in 10Y `EUR_USD_CSA` discount factor between natural cubic spline on $\ln D(t)$ and log-linear interpolation (both using MtM XCCY).
  - Compute `mtm_vs_cn_eur_csa_10y_df_diff`: difference in 10Y `EUR_USD_CSA` discount factor between the MtM resetting XCCY bootstrap and a constant-notional XCCY bootstrap (both using natural cubic spline).

### Stage 3: Portfolio Valuation, Coupled DV01/KR01, 45x45 Hedge Neutralization & Gamma/Cross-Gamma
- Value all 7 trades in `portfolio_book.json` in native currency and USD (converting EUR PVs at spot `fx_spot_eurusd`), strictly honoring each trade's CSA discounting curve (`USD_SOFR_OIS` for USD trades, `EUR_USD_CSA` for EUR trades under USD CSA, `EUR_ESTR_OIS` for EUR trades under EUR CSA) and distinguishing constant-notional (`EURUSD_CN_XCCY_10Y`) from MtM-resetting (`EURUSD_MTM_XCCY_10Y`) cross-currency valuation.
- **Coupled Multi-Curve Parallel DV01 & 45-Bucket KR01**: For every market quote curve (`USD_SOFR_OIS`, `USD_3M_FWD`, `EUR_ESTR_OIS`, `EUR_3M_EURIBOR`, `EURUSD_XCCY_BASIS`), compute central finite-difference sensitivities (`+/- 0.5 bp`, normalized per `+1 bp` quote increase) by **re-bootstrapping all 5 coupled curves** on every bump. Verify that the sum of the 9 bucketed KR01s per curve reconciles with the curve's parallel DV01.
- **Exact $45\times 45$ Market-Quote Benchmark Hedge Neutralization**: Define the 45 par benchmark instruments (at base market quotes, each scaled to **$1 USD-equivalent notional** at spot FX):
  - `USD_SOFR_OIS` (9 pillars): pay-fixed USD SOFR OIS par swap ($1 USD notional).
  - `USD_3M_FWD` (9 pillars): pay-fixed USD 3M IRS par swap ($1 USD notional).
  - `EUR_ESTR_OIS` (9 pillars): pay-fixed EUR €STR OIS par swap ($1/S_0$ EUR notional, PV converted to USD).
  - `EUR_3M_EURIBOR` (9 pillars): pay-fixed EUR 3M Euribor IRS par swap ($1/S_0$ EUR notional, PV converted to USD).
  - `EURUSD_XCCY_BASIS` (9 pillars): receive-USD / pay-EUR MtM resetting XCCY basis swap ($1/S_0$ EUR notional, PV converted to USD).
  Compute the $45\times 45$ central finite-difference Jacobian $J_{i,k} = \partial PV_{\text{bench},k}^{\text{USD}} / \partial q_i$ via coupled re-bootstrapping and solve $J \mathbf{h} = -\mathbf{g}_{\text{port}}$ for the exact vector of 45 hedge notionals (`hedge_notional_usd` in `kr01_matrix.csv`) that neutralizes every single portfolio KR01 bucket to `< 1e-6` USD.
- **Parallel Gamma & Cross-Gamma**: Using central finite differences with parallel bump `h = 1.0 bp` and coupled curve re-bootstrapping, compute portfolio second derivatives (in USD per $\text{bp}^2$):
  - `gamma_usd_sofr_ois_usd`, `gamma_eur_3m_irs_usd`, `gamma_xccy_basis_usd`
  - `cross_gamma_usd_ois_xccy_usd` ($\partial^2 PV / \partial q_{\text{USD\_OIS}}\,\partial q_{\text{XCCY}}$).

### Stage 4: CSA Collateral Convexity, Piterbarg CTD Optionality & In-Arrears Convexity
- **Cross-Currency CSA Quanto Adjustment** on `EUR_3M_IRS_10Y_USD_CSA` (receive fixed 3.10%, pay EUR 3M Euribor, notional 20M EUR):
  - Compare deterministic valuation under EUR CSA (`EUR_ESTR_OIS`) vs USD CSA (`EUR_USD_CSA`) to obtain `eur_10y_det_basis_switch_usd`.
  - Under a 1-factor Hull–White Gaussian EUR short-rate model ($a_E = 0.05$, $\sigma_E = 0.0085$) correlated with lognormal EUR/USD FX ($\sigma_{\text{FX}} = \text{fx\_ann\_vol\_252d}$, correlation $\rho_{E,\text{FX}} = -\text{rate\_fx\_corr\_252d}$ since `rate_fx_corr_252d` measures US rate vs USD-per-EUR), derive the exact lognormal quanto covariance drift adjustment on each quarterly EUR 3M compounding factor $1 + \alpha_j F_j$ under the USD-collateralized measure change from $\mathbb{Q}^{\text{EUR}, t_j}$ to $\mathbb{Q}^{\text{USD}, t_j}$. Report period-by-period values in `csa_convexity_schedule.csv`, total floating-leg PV impact (`eur_10y_quanto_float_adj_usd`), equivalent par-rate shift in bps, quanto-adjusted swap PV (`eur_10y_pv_usd_csa_quanto_adj_usd`), and total CSA adjustment relative to EUR CSA (`eur_10y_total_csa_adj_usd`).
- **Piterbarg Dual-Currency CTD Collateral Optionality**:
  - Model the EUR-numeraire funding basis spread $X(s) = r_{\text{EUR,CSA}}(s) - r_{\text{EUR,OIS}}(s)$ as a Gaussian Ornstein–Uhlenbeck process with instantaneous forward mean $\mu_X(s) = f_{\text{EUR,CSA}}(s) - f_{\text{EUR,OIS}}(s)$, mean-reversion speed $\kappa_b = 0.15$, and normal volatility $\sigma_b = 18\text{ bps}$.
  - Under dual-currency EUR/USD CTD collateralization, the effective EUR discount curve integrates $r_{\text{CTD}}(s) = r_{\text{EUR,OIS}}(s) + \mathbb{E}[\max(X(s), 0)]$ via **32-point Gauss–Legendre quadrature** over $[0, t]$, yielding $D_{\text{CTD}}(t)$ strictly below $\min(D_{\text{EUR,OIS}}(t), D_{\text{EUR,CSA}}(t))$ for all $t > 0$.
  - Record `df_eur_ctd` for every quarterly date in `csa_convexity_schedule.csv`, and re-value `EUR_3M_IRS_10Y_USD_CSA` (deterministic projected EUR 3M forwards discounted on $D_{\text{CTD}}(t)$) to report `df_eur_ctd_10y`, `eur_10y_pv_ctd_csa_usd`, and `eur_10y_ctd_vs_usd_csa_diff_usd = eur_10y_pv_ctd_csa_usd - eur_10y_pv_usd_csa_det_usd`.
- **USD 10Y 3M In-Arrears Timing Convexity**:
  - For a $20M notional, 10Y quarterly USD 3M floating leg fixed in-arrears at payment date $t_j$ (vs natural in-advance fixing) under a 1-factor Hull–White USD short-rate model ($a_U = 0.05$, $\sigma_U = \text{dgs10\_normal\_vol\_252d\_bps} \times 10^{-4}$), compute the exact timing convexity PV in USD (`usd_10y_in_arrears_convexity_usd`) and equivalent semi-annual `30/360` par swap rate shift in bps (`usd_10y_in_arrears_par_shift_bps`).

## Required Output Deliverables in `/app/output/`

1. `/app/output/bootstrapped_curves.csv` (9 rows, pillar order `0.5..20.0`), exact columns:
   `tenor_years,t_act365f,df_usd_sofr_ois,df_usd_3m_fwd,df_eur_estr_ois,df_eur_3m_euribor,df_eur_usd_csa,zero_usd_ois_pct,zero_eur_ois_pct,zero_eur_csa_pct,inst_fwd_usd_ois_pct,inst_fwd_eur_csa_pct,implied_fx_fwd,implied_fx_swap_pts_pips`
2. `/app/output/portfolio_valuation.csv` (7 rows, matching `portfolio_book.json` order), exact columns:
   `trade_id,ccy,csa_ccy,pv_native,pv_usd,dv01_usd_sofr_ois,dv01_usd_3m_irs,dv01_eur_estr_ois,dv01_eur_3m_irs,dv01_xccy_basis,total_dv01_usd`
3. `/app/output/kr01_matrix.csv` (45 rows: 5 curves in `quote_curve_order` × 9 pillars), exact columns:
   `curve_name,tenor_years,USD_SOFR_OIS_7Y_PAY,USD_3M_IRS_10Y_REC,USD_3M_SOFR_BASIS_5Y,EUR_3M_IRS_10Y_USD_CSA,EUR_3M_IRS_5Y_EUR_CSA,EURUSD_CN_XCCY_10Y,EURUSD_MTM_XCCY_10Y,portfolio_kr01_usd,hedge_notional_usd`
4. `/app/output/csa_convexity_schedule.csv` (40 quarterly rows `period_idx = 1..40`), exact columns:
   `period_idx,t_start,t_end,alpha_act360,df_eur_ois,df_eur_usd_csa,df_eur_ctd,fwd_eur_3m_pct,quanto_cov,fwd_eur_3m_quanto_pct,quanto_rate_adj_bps,quanto_cashflow_pv_usd`
5. `/app/output/bootstrap_report.json` with exact top-level structure:
   - `valuation_date`
   - `fred_diagnostics`: `n_valid_joint_dates`, `n_diff_obs`, `fx_spot_eurusd`, `sofr_pct`, `ecbdfr_pct`, `dgs2_pct`, `dgs10_pct`, `fx_ann_vol_252d`, `dgs2_normal_vol_252d_bps`, `dgs10_normal_vol_252d_bps`, `rate_fx_corr_252d`
   - `bootstrap_audit`: `interpolation`, `business_day_convention`, `xccy_bootstrap_instrument`, `max_repricing_err_bps_by_curve`, `max_overall_repricing_err_bps`, `min_inst_fwd_by_curve`, `all_forwards_positive`, `fx_fwd_10y`, `fx_swap_pts_10y_pips`, `spline_vs_loglinear_eur_csa_10y_df_diff`, `mtm_vs_cn_eur_csa_10y_df_diff`
   - `portfolio_summary`: `total_pv_usd`, `total_usd_sofr_ois_dv01_usd`, `total_usd_3m_irs_dv01_usd`, `total_eur_estr_ois_dv01_usd`, `total_eur_3m_irs_dv01_usd`, `total_xccy_basis_dv01_usd`, `total_kr01_sum_usd`, `parallel_vs_kr01_max_rel_diff`, `hedge_max_residual_kr01_usd`, `total_abs_hedge_notional_usd`, `gamma_usd_sofr_ois_usd`, `gamma_eur_3m_irs_usd`, `gamma_xccy_basis_usd`, `cross_gamma_usd_ois_xccy_usd`
   - `csa_convexity_audit`: `eur_10y_pv_eur_csa_usd`, `eur_10y_pv_usd_csa_det_usd`, `eur_10y_det_basis_switch_usd`, `rho_eur_fx_used`, `eur_10y_quanto_float_adj_usd`, `eur_10y_quanto_par_rate_shift_bps`, `eur_10y_pv_usd_csa_quanto_adj_usd`, `eur_10y_total_csa_adj_usd`, `df_eur_ctd_10y`, `eur_10y_pv_ctd_csa_usd`, `eur_10y_ctd_vs_usd_csa_diff_usd`, `usd_10y_in_arrears_convexity_usd`, `usd_10y_in_arrears_par_shift_bps`
