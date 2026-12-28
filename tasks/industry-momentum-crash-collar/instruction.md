# Industry Momentum with Dynamic Crash Collar

You are tasked with implementing and auditing a monthly-rebalanced 49-industry momentum strategy with a Daniel-Moskowitz style dynamic volatility and bear-market crash collar on real Kenneth French daily U.S. industry portfolio returns.

## Input Data (`/app/data/`)
- `/app/data/ind49_daily.csv`: Daily value-weighted percentage returns for 49 U.S. industry portfolios (2012–2025). Missing observations are encoded using Kenneth French sentinel values (`-99.99` or `-999`).
- `/app/data/factors_daily.csv`: Daily Fama-French 5 Factors (`Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, `RF`) plus Momentum (`Mom`), all in percentage points.

## Methodology & Rules (Strict No Look-Ahead)
1. **Data cleaning**: Replace any return `<= -90.0` with `NaN`, convert percentage points to decimals (`value / 100.0`), and intersect dates across both files sorted ascending.
2. **Rebalance schedule**: Rebalance on the **last trading day of each calendar month** `d` that has at least 504 prior trading days (`index >= 504`) and is not the final date in the sample. New target weights take effect on trading day `t + 1` (strict T+1 execution).
3. **12-1 Industry Momentum Signal**: On rebalance date `i`, compute compounded cumulative return for each industry over trading indices `[i - 251, i - 21]` inclusive (231 days, skipping the most recent 21 trading days). Require at least 220 non-missing daily returns in the window.
   - **Static WML target (`target_s`)**: Equal-weight long `+0.10` each in the top 10 industries and short `-0.10` each in the bottom 10 industries (gross exposure 2.0, dollar-neutral).
4. **Dynamic Crash Collar (`target_d`)**:
   - **Bear-market indicator**: Compute trailing 504-trading-day compounded total market return using `(Mkt-RF + RF)` over indices `[i - 503, i]` inclusive. `is_bear = True` iff this cumulative return is strictly `< 0.0`.
   - **Realized volatility scaling**: Evaluate the daily return series of `target_s` over trailing 126 trading days `[i - 125, i]` inclusive (filling any missing industry day with `0.0`), compute annualized sample volatility `rv_ann = std(ddof=1) * sqrt(252)`, and set `raw_scale = 0.12 / max(rv_ann, 0.04)`.
   - **Collar cap**: Clip `scale` to `[0.15, 0.35]` when `is_bear` is True, and `[0.15, 1.50]` otherwise. Set `target_d = target_s * scale`.
5. **Portfolio accounting & transaction costs**:
   - Track drifted weights daily (`w <- w * (1 + r_t)`). On rebalance execution day `t + 1`, compute turnover `sum(|w_target - w_drifted|)` and deduct one-way transaction cost of `15 bps` (`0.0015 * turnover`) from day `t + 1` portfolio return before applying `w_target` to day `t + 1` returns.
6. **Evaluation**:
   - Annualized return (CAGR using 252 trading days/year), annualized volatility (`ddof=1`), Sharpe (`mean / std * sqrt(252)`), Sortino (`mean * 252 / (sqrt(mean(r[r<0]^2)) * sqrt(252))`), max drawdown, Calmar (`ann_return / |max_dd|`).
   - Run OLS regression of `dynamic_wml_ret` on `[1, Mkt-RF, SMB, HML, RMW, CMA, Mom]` over all active backtest days; report annualized alpha (`intercept * 252`), classical OLS alpha t-stat, `beta_mkt`, and `beta_mom`.
   - Report compounded cumulative return over the 2020 stress window (`2020-02-01` through `2020-12-31` inclusive) for both sleeves.

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,static_wml_ret,dynamic_wml_ret` (only active backtest dates).
2. `/app/output/results.json` matching this exact schema:
```json
{
  "n_trading_days": int,
  "n_rebalances": int,
  "n_bear_rebalances": int,
  "mean_dynamic_scale": float,
  "mean_monthly_turnover_static": float,
  "mean_monthly_turnover_dynamic": float,
  "static_wml": {"ann_return": float, "ann_volatility": float, "sharpe": float, "sortino": float, "max_drawdown": float, "calmar": float},
  "dynamic_wml": {"ann_return": float, "ann_volatility": float, "sharpe": float, "sortino": float, "max_drawdown": float, "calmar": float},
  "ff6_regression_dynamic": {"alpha_annualized": float, "alpha_tstat": float, "beta_mkt": float, "beta_mom": float},
  "stress_2020_return": {"static_wml": float, "dynamic_wml": float}
}
```
