# ohlc-realized-vol-estimators

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/ohlc-realized-vol-estimators)

**Contributor record** — Polak collection (individual author unverified, imported by Dongzhikang).

## What the review observed

Independent rolling calculations distinguished the requested mean from the reference's root mean square, and incorrect rolling and term-structure outputs passed grading.

## Changes to check

- The reference uses the root mean square where the task asks for the arithmetic mean of rolling volatility estimates. Compute volatility within each window before averaging and compare the resulting term structure across all requested horizons.
- Range and plausibility checks can accept full-sample, rolling, and term-structure estimates that disagree with the price data. Recompute each estimator and verify its rolling statistics and reported summaries.
- The full-sample range estimators omit an eligible row, and the efficiency comparison overlooks differences in overnight coverage. Align observation windows with the instructions, qualify efficiency claims, and clarify whether the rolling series itself is a deliverable.
