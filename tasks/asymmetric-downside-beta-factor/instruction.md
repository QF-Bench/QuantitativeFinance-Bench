# Asymmetric Downside-Beta Dispersion Factor & Tail-Risk Audit

Implement an Ang-Chen-Xing asymmetric downside-beta risk factor on Kenneth French's 25 Size × Book-to-Market daily U.S. portfolios (2012–2025), construct an ex-ante market-beta-neutral long-short portfolio, and audit its Cornish-Fisher tail risk and stress-period behavior.

## Input Data (`/app/data/`)
- `/app/data/port25_daily.csv`: Daily value-weighted percentage returns for the 25 Size × BE/ME portfolios (`-99.99`/`-999` indicate missing values).
- `/app/data/factors_daily.csv`: Daily Fama-French 5 Factors (`Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, `RF`) in percentage points.

## Methodology (Strict No Look-Ahead)
1. **Cleaning**: Mask values `<= -90.0` as `NaN`, divide by `100.0`, align dates ascending, and compute excess portfolio returns `r_excess = r_port - RF`.
2. **Rebalance schedule**: Last trading day of each calendar month `i >= 252` (excluding the last date in the sample). Weights take effect on trading day `t + 1`.
3. **Asymmetric Beta Estimation (252-day trailing window `[i - 251, i]`)**:
   - Let `mu_m` be the window mean of `Mkt-RF`. Partition the 252 days into downside days (`Mkt-RF < mu_m`) and upside days (`Mkt-RF >= mu_m`).
   - For each of the 25 portfolios (filling any missing excess return with `0.0`), compute sample unconditional beta `b_all`, downside beta `b_dn`, and upside beta `b_up` (`cov / var` with `ddof=1`).
   - Define asymmetry score `asym = b_dn - b_up`.
4. **Ex-Ante Beta-Neutral Long-Short Construction**:
   - Long the 5 portfolios with the **lowest** `asym` (defensive/convex), short the 5 portfolios with the **highest** `asym` (crash-prone).
   - Let `beta_L = max(mean(b_all[long]), 0.25)` and `beta_H = max(mean(b_all[short]), 0.25)`. Set `raw_L = 1 / beta_L`, `raw_H = 1 / beta_H`, `norm = 2.0 / (raw_L + raw_H)`. Assign weight `+(raw_L * norm) / 5` to each long portfolio and `-(raw_H * norm) / 5` to each short portfolio (so total gross weight is `2.0` and ex-ante market beta is zero).
5. **Accounting & Costs**:
   - Drift weights daily using gross portfolio returns `w <- w * (1 + r_port)`. On day `t + 1`, compute turnover `sum(|w_target - w_drifted|)` and deduct `10 bps` (`0.0010 * turnover`) from day `t + 1` excess factor return `sum(w_target * r_excess_t+1) - tc`.
6. **Tail Risk & Stress Audit**:
   - Compute unbiased sample skewness (`scipy.stats.skew(..., bias=False)`) and excess kurtosis (`scipy.stats.kurtosis(..., fisher=True, bias=False)`).
   - Compute daily 99% Cornish-Fisher VaR (expressed as a positive loss) at `z = norm.ppf(0.01)` and empirical 99% Expected Shortfall (mean loss across all days with `r <= quantile(r, 0.01)`).
   - Compute ex-post realized market beta and downside beta of `factor_ret` against `Mkt-RF`, plus compounded returns over COVID crash (`2020-02-19` to `2020-03-23`) and 2022 rate shock (`2022-01-03` to `2022-10-12`).

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,factor_ret`.
2. `/app/output/results.json` matching the nested schema: `n_trading_days`, `n_rebalances`, `mean_beta_down`, `mean_beta_up`, `mean_asymmetry_spread`, `mean_monthly_turnover`, `performance` (`ann_return`, `ann_volatility`, `sharpe`, `max_drawdown`, `skewness`, `excess_kurtosis`), `tail_risk` (`cornish_fisher_var_99`, `empirical_es_99`, `expost_market_beta`, `expost_downside_beta`), `stress_windows` (`covid_crash_ret`, `rate_shock_2022_ret`).
