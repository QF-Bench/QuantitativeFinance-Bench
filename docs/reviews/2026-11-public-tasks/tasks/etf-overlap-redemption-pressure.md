# etf-overlap-redemption-pressure

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/etf-overlap-redemption-pressure)

**Contributor record** — Minxuan-Hu (introducing Git author).

## What the review observed

The grader accepted ratios reported in the wrong units, while independent holdings calculations distinguished the two concentration measures.

## Changes to check

- The grader silently converts percentage-point entries in columns specified as decimal ratios. Enforce the declared units while allowing reasonable rounding in correctly scaled values.
- Floating-point noise changes the ranking of economically equal redemption pressures and can change which scenario wins a tie. State a deterministic tie policy and check that equal pressures and tied scenarios follow it across the report.
- The two concentration measures use different weight bases, and the signed premium-transfer measure depends on its denominator. Define the whole-fund and scenario-sale normalizations separately and explain how the close-to-NAV gap is expressed in basis points.

## Optional improvements

- Consider identifying redemption-driven sales as a modeled pressure proxy so readers can distinguish the scenario from actual trading activity.
