# CDS Hazard Bootstrapping, Jamshidian HW1F Calibration, Bilateral CVA/DVA with 3-Factor Wrong-Way Risk, VM CSA Margining & Coupled Swaption Vega / CS01 / JTD

## Background

You are a senior quantitative analyst on an XVA trading and counterparty credit risk desk. Model Risk audited the legacy script `/app/data/xva_desk_audit.py` and flagged six critical production findings:

1. Forward-filling FRED holiday blanks and using `ddof=0` in historical rate/credit volatility and correlation diagnostics.
2. Hardcoding stale Hull–White 1-factor (HW1F) parameters instead of calibrating $(a_r, \sigma_r)$ to live ATM swaption normal volatilities via Jamshidian (1989) decomposition.
3. Using the credit-triangle approximation $\lambda \approx s / (1 - R)$ instead of bootstrapping exact piecewise-constant hazard rates with continuous protection-leg and accrued-on-default integration against the bootstrapped OIS curve.
4. Ignoring bilateral First-to-Default survival weighting, rate-credit Wrong-Way Risk (WWR), and counterparty-own credit contagion ($\rho_{C,B} = 0.50$) in a coupled 3-factor HW1F + CIR++ simulation.
5. Ignoring Two-Way Variation Margin (VM) CSA collateralization (symmetric thresholds, sticky Minimum Transfer Amount, and 1-month Margin Period of Risk requiring exact intra-quarter dirty swap valuation).
6. Using naive flat CS01 without piecewise-constant CDS re-bootstrapping, omitting coupled OIS DV01, omitting coupled swaption-vol CVA Vega (requiring Jamshidian re-calibration), and miscomputing Jump-to-Default (JTD) residual risk after 5Y CDS hedging.

Build a clean, deterministic production XVA engine reading `/app/data/` and writing all five validated deliverables to `/app/output/`.

## Input Files in `/app/data/`

- `SOFR.csv`, `DGS2.csv`, `DGS10.csv`, `BAA10Y.csv`: Official FRED daily historical series through `2024-03-28`.
- `ois_par_swaps.csv`: USD OIS par swap curve (`0.5Y` through `15Y`, semi-annual fixed leg `dt = 0.5`).
- `atm_swaptions.csv`: 5 USD ATM payer swaption Bachelier normal vol quotes (`1Yx2Y, 1Yx9Y, 2Yx8Y, 3Yx7Y, 5Yx5Y`, semi-annual underlying swap, normal vols in bps).
- `cds_quotes.csv`: Par CDS spread term structures (in bps) at pillars `1, 2, 3, 5, 7, 10` years for both the BBB counterparty (`CPTY_IG_BBB`) and own bank (`OWN_BANK_A`).
- `swap_netting_set.json`: Counterparty/own recovery rates (`0.40`), off-market 5Y counterparty CDS specification (100 bps running, $10M buy protection), and the 3-swap quarterly netting set (`IRS_10Y_PAY` $50M @ 3.75%, `IRS_7Y_PAY` $30M @ 3.95%, `IRS_5Y_REC` $25M @ 4.10%).
- `conventions.json`: Exact calibration, bootstrapping, simulation, VM CSA, and risk bump specifications.
- `xva_desk_audit.py`: Legacy defective script (schema reference only).

## Required Methodology & Exact Conventions

### Stage 1: FRED Diagnostics, OIS Bootstrap & Jamshidian HW1F Calibration
- **FRED Diagnostics**: Coerce `SOFR`, `DGS2`, `DGS10`, `BAA10Y` to numeric, drop missing values, filter to `observation_date <= "2024-03-28"`, take their chronological **inner join**, and compute valuation-date spot values plus 252-day (`np.diff`, last 252 differences, `ddof=1`, annualized by `sqrt(252)`) normal volatilities (in bps) of `DGS10` and `BAA10Y` and their daily-change Pearson correlation.
- **OIS Discount Curve**: Sequentially bootstrap `ois_par_swaps.csv` (`dt = 0.5` semi-annual fixed leg vs telescoping floating leg) with log-linear discount-factor interpolation between pillars and flat zero-rate extrapolation beyond the last pillar. Max repricing error must be `< 1e-8 bps`.
- **Jamshidian (1989) HW1F Calibration**: Under the Hull–White 1-factor short-rate model fitted exactly to the bootstrapped OIS curve, price each of the 5 ATM payer swaptions in `atm_swaptions.csv` (semi-annual fixed leg `dt = 0.5`) via exact Jamshidian zero-coupon bond option decomposition, invert the implied Bachelier normal volatility in bps, and calibrate $(a_r, \sigma_r)$ on bounds $a_r \in [0.005, 0.25]$, $\sigma_r \in [0.002, 0.030]$ via equal-weighted least squares in bps. Use the calibrated $(a_r, \sigma_r)$ in all downstream XVA pricing.

### Stage 2: Exact Piecewise-Constant CDS Hazard Bootstrapping
- Bootstrap piecewise-constant hazard rates $\lambda_k$ on the 6 CDS pillars (`1, 2, 3, 5, 7, 10` years) for both counterparty and own bank (`coupon_freq = 4`, accrual day-count factor `365/360`).
- Evaluate the protection leg and **accrued-on-default** premium leg via exact continuous analytical integration over every sub-interval formed by the union of OIS curve knots, CDS hazard knots, and quarterly coupon dates (where both instantaneous OIS forward rate $f$ and hazard rate $\lambda$ are piecewise constant).
- Repricing error across all 6 pillars for both curves must be `< 1e-8 bps`.
- Also report for each counterparty pillar the par spread ignoring accrued-on-default (`cpty_no_accrued_par_bps`), the 5Y accrued-on-default impact (`cpty_5y_accrued_on_default_impact_bps`), and the exact upfront value of buying $10M protection on the off-market 5Y counterparty CDS at 100 bps running (`off_market_5y_cds_upfront_usd`).

### Stage 3: 3-Factor Correlated HW1F + CIR++ Bilateral XVA, Credit Contagion & Two-Way VM CSA
- **Analytical $\rho = 0$ Verification**: Using the exact $T$-forward measure distribution of the HW1F state variable $x_{t_k}$ and **64-node Gauss–Hermite quadrature** across the 40 quarterly exposure dates $t_k = 0.25, \dots, 10.0$, compute exact analytical independence-case `analytic_rho0_ucva_usd` and verify Monte Carlo agreement within `< 2%`.
- **3-Factor Correlated Stochastic Intensity Model**:
  - Simulate monthly steps (`12` steps/year over `10` years = `120` steps) with `20,000` antithetic pairs (`40,000` total paths, `np.random.default_rng(20240328)` drawing `Zr_h`, `Zc_h`, `Zb_h` of shape `(20000, 120)` in order and concatenating `[Z, -Z]`).
  - Short-rate factor $x_t$ evolves via exact OU transition with calibrated $(a_r, \sigma_r)$ and exact OIS drift shift $\phi(t)$ integrated cleanly over each monthly step; discount factor along each path uses trapezoidal integration of $x_t$.
  - Counterparty and own stochastic default intensities follow shifted CIR++ processes $\lambda_t^i = y_t^i + \psi^i(t)$ (`cir_cpty`: $\kappa=0.50, \theta=0.009, \sigma=0.085, y_0=0.009$; `cir_own`: $\kappa=0.50, \theta=0.004, \sigma=0.055, y_0=0.004$), full-truncation Euler discretization with exact cumulative deterministic shift $\Psi^i(t_k)$ matching the bootstrapped CDS survival curve $Q^i_{\text{mkt}}(t_k)$ via the closed-form CIR zero-coupon bond formula. Verify that monthly deterministic shift increments are strictly positive for both curves.
  - Couple $(dW^r, dW^C, dW^B)$ via an **exact $3\times 3$ lower-triangular Cholesky factorization** enforcing $\text{Corr}(dW^r, dW^C) = \rho_{r,C}$, $\text{Corr}(dW^r, dW^B) = \rho_{r,B} = 0.20$, and **counterparty-own credit contagion** $\text{Corr}(dW^C, dW^B) = \rho_{C,B} = 0.50$.
- **Bilateral First-to-Default & WWR Sweep**:
  - At the 40 quarterly monitoring dates $t_k$, evaluate pathwise discounted unilateral (`UCVA`, `UDVA`) and bilateral First-to-Default (`BCVA`, `BDVA`, using trapezoidal survival weighting of the other party over each quarterly interval) across $\rho_{r,C} \in \{-0.5, 0.0, 0.4, 0.6, 0.75\}$ (base case $\rho_{r,C} = 0.60, \rho_{r,B} = 0.20, \rho_{C,B} = 0.50$).
  - Verify martingale/curve recovery on every sweep point: $|\mathbb{E}[e^{-\int_0^{10} r_s ds}] - P_{\text{OIS}}(0,10)| < 10^{-3}$ and $|\mathbb{E}[S_i(10)] - Q_{\text{mkt}}^i(10)| < 10^{-3}$.
  - Quantify the **credit contagion impact** (`contagion_bcva_impact_usd`): difference in base BCVA between $\rho_{C,B} = 0.50$ and $\rho_{C,B} = 0.0$ (holding $\rho_{r,C} = 0.60, \rho_{r,B} = 0.20$ and CRNs fixed).
- **Two-Way Variation Margin (VM) CSA with Threshold, Sticky MTA & 1-Month MPOR**:
  - Evaluate exact netting-set MTM $V(t_m)$ at all `120` monthly dates: on quarterly coupon dates use standard ex-coupon HW1F swap valuation; on intra-quarter monthly dates $t_m \in (t_{\text{prev}}, t_{\text{next}})$ use exact pathwise dirty MTM incorporating the quarterly floating rate fixed at $t_{\text{prev}}$ from the pathwise HW1F discount bond $P(t_{\text{prev}}, t_{\text{next}}; x_{t_{\text{prev}}})$.
  - Maintain a pathwise collateral balance $C_m$ ($C_0 = 0$) updated at every monthly margin call $m = 1, \dots, 120$: target collateral $C_m^* = \max(V_m - H_C, 0) - \max(-V_m - H_B, 0)$ with symmetric thresholds $H_C = H_B = \$1{,}000{,}000$ and sticky Minimum Transfer Amount $\text{MTA} = \$250{,}000$ (update $C_m = C_m^*$ if $|C_m^* - C_{m-1}| \ge \text{MTA}$, else retain $C_{m-1}$).
  - Under **1-month MPOR**, collateralized exposure at each quarterly monitoring date $t_k$ uses the lagged collateral balance $C(t_k - 1\text{m})$ posted one month prior: $E_{\text{coll}}^+(t_k) = \max(V(t_k) - C(t_k - 1\text{m}), 0)$ and $E_{\text{coll}}^-(t_k) = \max(-(V(t_k) - C(t_k - 1\text{m})), 0)$. Compute `coll_bcva_usd`, `coll_bdva_usd`, `coll_net_bva_usd`, `collateral_bcva_reduction_pct`, `coll_peak_pfe95_usd`, and the collateralized profile columns in `exposure_profile.csv` and `wwr_sensitivity.csv`.

### Stage 4: Coupled CRN Risk Sensitivities (CS01, OIS DV01, Swaption Vega) & JTD Hedge Audit
All sensitivities use forward `+1.0 bp` bumps with Common Random Numbers (CRN):
- **Bucketed & Parallel CS01**: Bump each counterparty/own CDS pillar individually by `+1 bp` (and all pillars in parallel by `+1 bp`), **re-bootstrap** the piecewise-constant hazard curve and CIR++ shift $\Psi(t_k)$, and compute `ucva_cs01_usd`, `bcva_cs01_usd`, `net_bva_cs01_usd`, `own_udva_cs01_usd`, `own_bdva_cs01_usd`, and par CDS unit CS01 per $1M notional (`cpty_cds_unit_cs01_per_1m_usd`).
- **Coupled Parallel OIS DV01**: Bump all OIS par swap rates by `+1 bp`, re-bootstrap the OIS curve and both CDS hazard curves (holding calibrated HW1F $(a_r, \sigma_r)$ fixed), re-run CRN HW1F+CIR++ MC, and report `netting_set_pv0_ois_dv01_usd`, `ucva_ois_dv01_usd`, and `bcva_ois_dv01_usd`.
- **Coupled Swaption-Vol CVA Vega**: Bump all 5 ATM swaption normal vols in `atm_swaptions.csv` by `+1 bp`, **re-calibrate** HW1F $(a_r^{\text{up}}, \sigma_r^{\text{up}})$ via Jamshidian decomposition, re-run CRN MC, and report `vega_bumped_a_r`, `vega_bumped_sigma_r`, `ucva_swaption_vega_usd`, `bcva_swaption_vega_usd`, and `coll_bcva_swaption_vega_usd`.
- **Jump-to-Default (JTD) & 5Y CDS Hedge Audit**: Compute the CS01-neutral 5Y counterparty CDS protection notional matching `parallel_bcva_cs01_usd` using the parallel `+1 bp` 5Y par CDS CS01 per $1M (`cds_5y_parallel_cs01_per_1m_usd`), and report `gross_lgd_t0_usd = (1 - R_C) * max(PV_0, 0)`, `unhedged_jtd_loss_usd = gross_lgd_t0_usd - base_bcva_usd`, and `hedged_jtd_loss_usd = unhedged_jtd_loss_usd - (1 - R_C) * cs01_neutral_5y_cds_hedge_notional_usd`.

## Required Output Deliverables in `/app/output/`

1. `/app/output/credit_curves.csv` (6 rows, pillars `1..10`), exact columns:
   `tenor_years,ois_df,cpty_par_spread_bps,cpty_hazard_rate_bps,cpty_survival_prob,cpty_rpv01_paid,cpty_rpv01_accrued,cpty_repricing_err_bps,cpty_no_accrued_par_bps,own_par_spread_bps,own_hazard_rate_bps,own_survival_prob,own_rpv01_paid,own_rpv01_accrued,own_repricing_err_bps`
2. `/app/output/exposure_profile.csv` (40 quarterly rows `date_idx = 1..40`), exact columns:
   `date_idx,time_years,ois_df,cpty_survival_prob,own_survival_prob,ee_discounted_usd,ene_discounted_usd,ee_undiscounted_usd,pfe95_undiscounted_usd,coll_ee_discounted_usd,coll_pfe95_undiscounted_usd,incremental_ucva_usd,incremental_bcva_usd,incremental_coll_bcva_usd,incremental_udva_usd,incremental_bdva_usd`
3. `/app/output/wwr_sensitivity.csv` (5 rows, `rho_r_c = -0.5, 0.0, 0.4, 0.6, 0.75`), exact columns:
   `rho_r_c,ucva_usd,ucva_se_usd,udva_usd,bcva_usd,bdva_usd,net_bva_usd,coll_bcva_usd,wwr_multiplier_ucva,wwr_multiplier_bcva,ois_10y_mc_err,cpty_q10_mc_err,own_q10_mc_err`
4. `/app/output/cs01_jtd_risk.csv` (6 rows, pillars `1..10`), exact columns:
   `tenor_years,cpty_par_spread_bps,ucva_cs01_usd,bcva_cs01_usd,net_bva_cs01_usd,own_udva_cs01_usd,own_bdva_cs01_usd,cpty_cds_unit_cs01_per_1m_usd`
5. `/app/output/xva_report.json` with exact top-level sections and keys:
   - `valuation_date`
   - `fred_diagnostics`: `n_valid_joint_dates`, `n_diff_obs`, `sofr_pct`, `dgs2_pct`, `dgs10_pct`, `baa10y_pct`, `dgs10_normal_vol_252d_bps`, `baa10y_normal_vol_252d_bps`, `rate_credit_corr_252d`
   - `hw1f_calibration`: `calibrated_a_r`, `calibrated_sigma_r`, `swaption_vol_rmse_bps`, `vega_bumped_a_r`, `vega_bumped_sigma_r`
   - `curve_bootstrap_audit`: `ois_max_repricing_err_bps`, `ois_df_5y`, `ois_df_10y`, `cpty_max_cds_repricing_err_bps`, `own_max_cds_repricing_err_bps`, `cpty_5y_accrued_on_default_impact_bps`, `cpty_10y_survival_prob`, `own_10y_survival_prob`, `off_market_5y_cds_upfront_usd`
   - `xva_summary`: `netting_set_pv0_usd`, `min_monthly_cirpp_shift_cpty`, `min_monthly_cirpp_shift_own`, `analytic_rho0_ucva_usd`, `mc_rho0_ucva_usd`, `analytic_vs_mc_rho0_ucva_rel_err`, `base_rho_r_c`, `base_rho_r_b`, `base_rho_c_b`, `base_ucva_usd`, `base_ucva_se_usd`, `base_udva_usd`, `base_bcva_usd`, `base_bdva_usd`, `base_net_bva_usd`, `contagion_bcva_impact_usd`, `base_wwr_multiplier_ucva`, `base_wwr_multiplier_bcva`, `peak_ee_undiscounted_usd`, `peak_pfe95_undiscounted_usd`, `coll_bcva_usd`, `coll_bdva_usd`, `coll_net_bva_usd`, `collateral_bcva_reduction_pct`, `coll_peak_pfe95_usd`
   - `risk_and_jtd`: `bucketed_ucva_cs01_sum_usd`, `parallel_ucva_cs01_usd`, `bucketed_bcva_cs01_sum_usd`, `parallel_bcva_cs01_usd`, `parallel_net_bva_cs01_usd`, `bucketed_vs_parallel_bcva_cs01_rel_diff`, `parallel_own_udva_cs01_usd`, `parallel_own_bdva_cs01_usd`, `netting_set_pv0_ois_dv01_usd`, `ucva_ois_dv01_usd`, `bcva_ois_dv01_usd`, `ucva_swaption_vega_usd`, `bcva_swaption_vega_usd`, `coll_bcva_swaption_vega_usd`, `cds_5y_parallel_cs01_per_1m_usd`, `cs01_neutral_5y_cds_hedge_notional_usd`, `gross_lgd_t0_usd`, `unhedged_jtd_loss_usd`, `hedged_jtd_loss_usd`
