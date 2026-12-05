# merton-jump-diffusion

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/merton-jump-diffusion)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent estimation reproduced the fitted likelihood, while two independent pricing calculations disagreed with the reference option prices.

## Changes to check

- The Poisson weights in the pricing series are inconsistent with the conditional Black–Scholes terms. Compare the complete mixture with an independent conditional valuation, including convergence of the tail.
- The physical drift used for calibration is a fixed proxy, whereas the task describes it as the process's expected return. State and justify the proxy, or fit a drift consistent with the jump parameters.
- Recompute the likelihood at the submitted parameters, compare fit quality, and reprice each reported implied volatility. Derive the Black–Scholes comparisons and summaries from the validated price grids.
