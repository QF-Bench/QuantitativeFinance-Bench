# fx-forward-cross-rate

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/fx-forward-cross-rate)

**Contributor record** — Bo Chen (bochencs).

## What the review observed

Independent discounted cash flows exposed a missing discount factor in the reported forward value. The grader also accepted forward points and currency exposures inconsistent with the contracts.

## Changes to check

- The reference values the forward using a maturity payoff difference without discounting it to the valuation date. Check the remaining maturity, quote-currency discounting and conversion to USD for each long and short trade.
- The currency exposure calculation substitutes today's forward rate for the rate agreed at trade inception. Define whether exposure means contractual settlement amounts or discounted sensitivities and reconcile each leg with that definition.
- The supplied historical spots share one observation date, while the trades have different inception dates. Specify the attribution baseline and the meaning of carry, then confirm that the components reconcile to the discounted valuation.
- Independently verify the individual forward points, currency exposures and attribution components from the market data and trade terms. Matching portfolio totals alone does not establish the per-trade values.
