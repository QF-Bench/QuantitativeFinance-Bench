# Weekly Short-Term Industry Reversal with Dispersion Gate & Cost Breakeven Audit

Implement a weekly-rebalanced, dollar- and beta-neutral 5-day short-term reversal portfolio across Kenneth French's 49 U.S. industries (2014–2025), incorporating a cross-sectional return-dispersion shock gate, Ridge-regularized rolling market-beta neutralization, explicit transaction-cost breakeven calculation, and Newey-West HAC t-statistics.

## Input Data (`/app/data/`)
- `/app/data/ind49_daily.csv`: Daily value-weighted percentage returns for 49 industries (`-99.99`/`-999` sentinel missing values).
- `/app/data/factors_daily.csv`: Daily Fama-French 5 Factors plus Kenneth French `ST_Rev` factor in percentage points.

## Methodology (Strict No Look-Ahead)
1. **Cleaning**: Mask values `<= -90.0` as `NaN`, convert `% -> decimal`, align dates ascending.
2. **Weekly Rebalance**: Last trading day of each ISO year-week with `i >= 252` (excluding final date). Weights take effect on day `t + 1`.
3. **5-Day Return & Dispersion Gate**:
   - Compute rolling 5-day compounded return `ret5` per industry (filling missing daily returns with `0.0`), and cross-sectional sample std `cs_disp = std(ret5, ddof=1)` across the 49 industries.
   - If `cs_disp[i] > quantile(cs_disp[i-251 : i+1], 0.85)`, trigger the dispersion shock gate and set target weights to all zeros (`0.0`).
4. **Dollar- & Beta-Neutral Projection**:
   - Otherwise, compute trailing 60-day Ridge-shrunk market betas on `[i - 59, i]` against `Mkt-RF`: `beta_j = ((r_j - mean(r_j)) · (m - mean(m))) / (||m - mean(m)||^2 + 0.0005 * 60)`.
   - Form standardized reversal score `s = -(ret5[i] - mean(ret5[i])) / std(ret5[i], ddof=1)`.
   - Project `s` orthogonally to the two columns `[1, betas]` via least squares: `w_proj = s - C (C^+ s)`, and normalize to unit gross leverage `sum(|w_proj|) = 1.0`.
5. **Accounting, Breakeven Cost & HAC Stats**:
   - Drift weights daily (`w <- w * (1 + r)`). Compute both gross daily return and net daily return subtracting `10 bps` (`0.0010 * turnover`) on day `t + 1`.
   - Compute `breakeven_oneway_cost_bps = (sum(gross_ret) / sum(turnovers)) * 10000`.
   - Compute 10-lag Bartlett-kernel Newey-West HAC t-statistic for mean daily return on both gross and net sleeves, and correlation between `gross_ret` and Kenneth French `ST_Rev`.

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,gross_ret,net10bps_ret`.
2. `/app/output/results.json` with `n_trading_days`, `n_rebalances`, `n_dispersion_gated_weeks`, `mean_weekly_turnover`, `breakeven_oneway_cost_bps`, `corr_with_kf_strev`, `gross`, and `net_10bps` (each with `ann_return`, `ann_volatility`, `sharpe`, `max_drawdown`, `nw_tstat_lag10`).
