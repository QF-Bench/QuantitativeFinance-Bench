# G10 FX Macro Carry-Momentum Overlay with Ledoit-Wolf Shrinkage

Implement a collateralized monthly-rebalanced G10 foreign-exchange overlay across six major currency ETFs (`FXE, FXY, FXB, FXA, FXC, FXF`) collateralized by `SHY`, combining volatility-scaled time-series & cross-sectional momentum, a U.S. short-rate / dollar hawkish regime tilt (`IRX` and `UUP`), and analytical Ledoit-Wolf mean-variance sizing.

## Input Data (`/app/data/`)
- `/app/data/fx_macro_prices.csv`: Daily adjusted close prices for `FXE, FXY, FXB, FXA, FXC, FXF, UUP, SHY`, plus 13-week U.S. T-Bill yield (`IRX`, %) and 10Y Treasury yield (`TNX`, %) from 2014–2025.

## Methodology (Strict No Look-Ahead)
1. **Cleaning**: Drop rows where all 8 core ETFs (`FXE..FXF, UUP, SHY`) are missing, forward-fill single-series gaps, drop leading NaNs, and compute simple daily returns for the 8 ETFs aligned with `IRX` and `TNX`.
2. **Rebalance schedule**: Last trading day of each calendar month with return index `i >= 126` (excluding final date). Active FX overlay weights take effect on trading day `t + 1`.
3. **Signals on rebalance date `i`**:
   - Compute 63-day and 126-day compounded returns (`r63, r126`) and 63-day volatility `v63 = std(ddof=1) * sqrt(63)` for each of the 6 FX ETFs.
   - `ts_sig = 0.5 * clip(r63 / max(v63, 1e-4), -2, 2) + 0.5 * clip(r126 / max(v63 * sqrt(2), 1e-4), -2, 2)`, and cross-sectional demeaned `cs_sig = ts_sig - mean(ts_sig)`.
   - **Hawkish USD regime**: True iff `IRX[i] > 3.0` and 63-day compounded `UUP` return `> 0.0`. Set `alpha = 0.5 * ts_sig + 0.5 * cs_sig - (0.35 if hawkish else 0.0)`.
4. **Shrinkage Mean-Variance Sizing**:
   - Compute 126-day analytical Ledoit-Wolf covariance shrunk toward scaled identity (annualized by `252`), solve `(Sigma + 1e-6 * I) w_mv = alpha`, scale to `8.0%` annualized ex-ante active volatility, and cap gross active FX leverage `sum(|w|) <= 1.5`.
5. **Accounting & Costs**:
   - Daily strategy return equals `r_SHY + sum(w_fx * r_fx) - tc`, where `tc = 0.0005 * sum(|w_target - w_drifted|)` (`5 bps` one-way) is charged on rebalance execution day `t + 1`. Drift FX overlay weights daily (`w <- w * (1 + r_fx)`). Net USD exposure at rebalance is `-sum(w_target)`.
   - Also compute 2022 USD surge window (`2022-01-03` through `2022-10-31`) cumulative returns for both strategy and `UUP`.

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,strategy_ret,uup_ret`.
2. `/app/output/results.json` with `n_trading_days`, `n_rebalances`, `n_hawkish_usd_months`, `mean_net_usd_exposure`, `mean_monthly_turnover`, `strategy`, `uup_benchmark` (`ann_return`, `ann_volatility`, `sharpe`, `max_drawdown`), and `usd_surge_2022_ret` (`strategy`, `uup`).
