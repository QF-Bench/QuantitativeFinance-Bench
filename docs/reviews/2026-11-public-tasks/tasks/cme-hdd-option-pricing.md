# cme-hdd-option-pricing

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/cme-hdd-option-pricing)

**Contributor record** — Xin Lan (xinlan-technology).

## What the review observed

Recalculating the historical weather payoff in the contract's degree-day units materially changed its value. The grader accepted incorrect annual heating-degree totals and missing model diagnostics.

## Changes to check

- The reference computes heating degree days in Celsius while applying a strike and tick specified for a Fahrenheit contract. Align the index, strike and tick units, then verify that converting units preserves the option payoff and sensitivities.
- Check daily heating degree days and seasonal totals against the cleaned weather observations. Verify the temperature-model diagnostics and reconcile simulated prices and sensitivities across the outputs.
