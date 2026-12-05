# zero-coupon-bootstrapping

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/zero-coupon-bootstrapping)

**Contributor record** — Zhikang Dong (Dongzhikang).

## What the review observed

Independent bootstrapping exposed par instruments that did not reprice consistently and forward rates whose labels misstated their tenors.

## Changes to check

- Use the final curve's interpolation convention when solving each par quote. Make the coupon indices unambiguous and compute each one-year forward over the year ending at the reported maturity.
- Independently reprice the original par quotes with the submitted curve and reconstruct all the reported forwards. Set tolerances that reflect the precision of the quotes and curve.
