# Credit HY/IG Volatility-Regime & Duration Rotation Backtest

Implement a weekly-rebalanced credit rotation strategy across High Yield (`HYG`), Investment Grade (`LQD`), Intermediate Treasuries (`IEF`), and Short-Term Treasuries (`SHY`) governed by VIX stress regimes, equity-credit correlation, credit momentum, and 10Y Treasury yield momentum (`TNX`).

## Input Data (`/app/data/`)
- `/app/data/credit_etf_prices.csv`: Daily adjusted close prices for `HYG, LQD, IEF, TLT, SHY, SPY`, plus `VIX` index level and `TNX` (10Y Treasury yield × 10) from 2014–2025. Note that `VIX` includes non-NYSE calendar rows where ETF prices are missing.

## Methodology (Strict No Look-Ahead)
1. **Calendar & return cleaning**: Drop rows where all 6 ETFs (`HYG, LQD, IEF, TLT, SHY, SPY`) are missing, forward-fill any remaining single-column gaps, drop leading rows with remaining `NaN`s, and compute daily simple percentage returns for the 6 ETFs aligned with `VIX` and `TNX`.
2. **Weekly rebalance schedule**: Rebalance on the last trading day of each ISO year-week with return-index `i >= 126` (excluding the final date). Target weights take effect on trading day `t + 1`.
3. **Regime signals at rebalance date `i`**:
   - `v_today = VIX[i]`, `v_ma63 = mean(VIX[i-62 : i+1])`
   - `hy_mom63 = prod(1 + r_HYG[i-62:i+1]) - prod(1 + r_IEF[i-62:i+1])`
   - `eq_cr_corr = corr(r_HYG[i-59:i+1], r_SPY[i-59:i+1])`
   - `rate_chg63 = TNX[i] - TNX[i-63]`
4. **Regime base weights (`HYG, LQD, IEF, SHY`)**:
   - **Defensive**: if `v_today > 25.0` or (`v_today > 1.20 * v_ma63` and `hy_mom63 < 0.0`):
     - If `rate_chg63 > 0.40` (rising yields): `{HYG: 0.00, LQD: 0.10, IEF: 0.15, SHY: 0.75}`
     - Else: `{HYG: 0.00, LQD: 0.15, IEF: 0.35, SHY: 0.50}`
   - **Risk-On**: else if `hy_mom63 > 0.0` and `v_today < 20.0` and `eq_cr_corr < 0.80`: `{HYG: 0.55, LQD: 0.30, IEF: 0.15, SHY: 0.00}`
   - **Cautious**: otherwise `{HYG: 0.20, LQD: 0.35, IEF: 0.25, SHY: 0.20}`.
5. **Inverse-volatility blend**: On the 4 allocation assets, compute trailing 63-day sample std (`ddof=1`, clipped below at `1e-4`), form inverse-vol weights restricted to assets with `base_cap > 0` normalized to sum to 1, and set `w_target = 0.5 * base_cap + 0.5 * inv_v`.
6. **Accounting & costs**: Drift weights daily (`w <- w*(1+r) / sum(w*(1+r))`). On execution day `t + 1`, charge `10 bps` (`0.0010 * sum(|w_target - w_drifted|)`) transaction cost. Benchmark is static daily-rebalanced `0.5 * r_HYG + 0.5 * r_LQD`. Track arithmetic cumulative sleeve return attribution `sum_t (w_{i,t} * r_{i,t})`.

## Required Outputs (`/app/output/`)
1. `/app/output/daily_returns.csv` with columns `date,strategy_ret,benchmark_ret`.
2. `/app/output/results.json` containing `n_trading_days`, `n_rebalances`, `regime_counts` (`risk_on`, `cautious`, `defensive`), `mean_weekly_turnover`, `strategy`, `benchmark_50hy_50ig` (each with `ann_return`, `ann_volatility`, `sharpe`, `max_drawdown`, `daily_cvar_95`), `information_ratio_vs_bench`, and `cumulative_return_attribution` (`HYG`, `LQD`, `IEF`, `SHY`).
