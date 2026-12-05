# geometric-mean-reverting-jd

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/geometric-mean-reverting-jd)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

An independent calculation reproduced the model calibration and yield moments, yet the grader also accepted a forecast curve that was flat at every horizon.

## Changes to check

- The reported quantities forecast future Treasury yields under a historical model, but their labels imply market forward rates. Use forecast terminology and state the model assumptions, or specify a pricing measure and curve calibration for market forwards.
- Verify calibration and analytic moments against the supplied yield history, then reconcile the forecasts at each horizon. Compare Monte Carlo results with the analytic values using sampling uncertainty.
