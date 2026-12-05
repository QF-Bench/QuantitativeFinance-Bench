# cir-bond-pricing

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/cir-bond-pricing)

**Contributor record** — Individual author unverified.

## What the review observed

Independent calculations confirmed the bond-pricing formula for given parameters and identified a missing mean-reversion factor in the transition model.

## Changes to check

- The stated CIR transition scaling and the implementation of mean reversion disagree. Check the transition law against its known conditional mean before refitting the model and updating downstream prices.
- Clarify how observation dates determine elapsed time and how historical calibration relates to the pricing measure. Describe interval-average forwards and distinguish a comparison with published par yields from a fit to zero-coupon yields.
- Verify calibration against the observations, recompute prices from the fitted CIR parameters, and derive the reported market comparison from those prices.
