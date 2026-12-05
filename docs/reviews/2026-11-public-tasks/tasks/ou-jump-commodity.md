# ou-jump-commodity

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/ou-jump-commodity)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent calculations supported the reference calibration and moments, yet the grader also accepted a different model inconsistent with the commodity data.

## Changes to check

- Recompute the commodity-model calibration and conditional moments from the price data. Derive the Monte Carlo comparison errors from the reported estimates and assess them against sampling uncertainty.
- The instructions ask for the mean and standard deviation of daily changes, but the reference prints them only to the console. Specify where to report these statistics and verify them there if they are required deliverables.

## Optional improvements

- Large residuals are evidence of candidate jumps, but a threshold alone cannot identify which movements came from a separate jump process. Describe the threshold as a detection heuristic and label the resulting calibration accordingly.
