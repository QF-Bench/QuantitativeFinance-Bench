# variance-swap-replication

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/variance-swap-replication)

**Contributor record** — Julien Yu (yyu56253).

## What the review observed

Independent implied-volatility inversion repriced the option quotes, and applying the standard finite-interval trapezoidal rule gave a different variance from the prescribed calculation.

## Changes to check

- The difference between the implied variance strike and at-the-money implied variance measures a smile effect. Name it accordingly or explain the additional assumption needed to interpret it as a proxy for the variance risk premium.
- The endpoint weights differ from finite-interval trapezoidal weights. Document the endpoint extrapolation implied by the chosen approximation, or use the finite-interval convention and update the reference values.

## Optional improvements

- Consider reporting per-strike inclusion decisions, prices, weights and implied-volatility repricing residuals so owners can verify the cleaning and inversion steps.
