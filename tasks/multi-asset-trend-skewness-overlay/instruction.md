# Multi-Asset Time-Series Trend with Skewness Overlay & Ledoit-Wolf Volatility Targeting

Implement a monthly-rebalanced multi-asset CTA trend strategy spanning equities (`SPY, EFA, EEM`), Treasury bonds (`TLT`), gold (`GLD`), energy (`USO`), broad commodities (`DBC`), and U.S. Dollar (`UUP`) with a trailing skewness crash-penalty overlay, analytical Ledoit-Wolf shrinkage covariance volatility targeting, and Euler risk-contribution decomposition.

## Input Data (`/app/data/`)
- `/app/data/multi_asset_prices.csv`: Daily adjusted close prices (2014–2025) for `SPY, TLT, GLD, USO, DBC, UUP, EFA, EEM`.

## Methodology (Strict No Look-Ahead)
1. **Returns**: Drop all-NaN rows, forward-fill any single-series gaps, drop leading NaNs, and compute simple daily returns.
2. **Rebalance schedule**: Last trading day of each calendar month with return index `i >= 252` (excluding the final date). Target weights take effect on trading day `t + 1`.
3. **Multi-horizon trend signal**: For horizons `h in [21, 63, 126, 252]`, compute horizon compounded return divided by `max(std(ddof=1) * sqrt(h), 1e-4)` over `[i - h + 1, i]`, clip each to `[-2.0, +2.0]`, and average equally (`0.25` each) to form `sig`.
4. **Skewness penalty overlay**: Compute unbiased sample skewness (`scipy.stats.skew(..., bias=False)`) over `[i - 125, i]` for each asset. Multiply `sig` by `0.5` whenever `(sig > 0 and skew < -0.5)` or `(sig < 0 and skew > 0.5)`; otherwise keep `1.0`.
5. **Ledoit-Wolf Shrinkage Volatility Target**:
   - Compute `w_raw = adj_sig / max(vol63_ann, 0.04)` where `vol63_ann = std(rets[i-62:i+1], ddof=1) * sqrt(252)`.
   - Compute analytical Ledoit-Wolf covariance shrunk toward scaled identity `F = (tr(S)/N) * I` on the 126-day return matrix `X` (using MLE sample covariance `S = Xc^T Xc / T`), annualized by `252`.
   - Scale `w_raw` to `10.0%` annualized ex-ante volatility (`0.10 / sqrt(w^T Sigma w)`), and cap gross leverage `sum(|w|) <= 2.0`.
6. **Euler risk contributions & accounting**: Record Euler risk share `w_j * (Sigma w)_j / (w^T Sigma w)` at each rebalance. Drift weights daily (`w <- w * (1 + r)`). Deduct `8 bps` (`0.0008 * sum(|w_target - w_drifted|)`) transaction cost on day `t + 1`. Compare against daily equal-weight benchmark across all 8 assets.

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,strategy_ret,equal_weight_ret`.
2. `/app/output/results.json` with `n_trading_days`, `n_rebalances`, `mean_gross_leverage`, `mean_monthly_turnover`, `strategy`, `equal_weight_benchmark` (`ann_return`, `ann_volatility`, `sharpe`, `max_drawdown`), and `mean_euler_risk_share` (dict keyed by the 8 tickers).
