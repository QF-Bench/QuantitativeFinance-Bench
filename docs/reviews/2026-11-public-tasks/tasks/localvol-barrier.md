# localvol-barrier

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/localvol-barrier)

**Contributor record** — Jingyi Jia (Jingyi-Jia).

## What the review observed

Computing sampling uncertainty from antithetic pairs changed the reported standard errors without changing the prices, and the grader accepted incorrect derivatives and standard errors.

## Changes to check

- The inferred forward curve and the zero-carry assumptions in the local-volatility surface and simulation are inconsistent. Choose one carry convention across quotation, currency conversion and pricing, then check that the resulting model reprices the vanilla surface.
- Antithetic paths are dependent, so a standard error computed as if all individual payoffs were independent can misstate uncertainty. Verify each reported standard error using the independent pairs as the sampling units.
- The grader does not establish that the reported surface derivatives, local volatilities and uncertainty estimates agree with the submitted data. Recompute the surface quantities from the call grid and compare the uncertainty estimates with a pair-aware calculation.
- Equally spaced monitoring intervals can fall at different times from the UTC closes specified by the contract. Align the simulation with the stated close times and document the treatment of the final partial day, or specify the evenly spaced convention in the contract.
