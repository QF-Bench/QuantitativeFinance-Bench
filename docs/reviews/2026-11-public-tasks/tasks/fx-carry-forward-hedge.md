# fx-carry-forward-hedge

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/fx-carry-forward-hedge)

**Contributor record** — Jingyi Jia (introducing Git author).

## What the review observed

The grader accepted incorrect signals, correlations, and option sensitivities, while independent finite differences supported only the single-clock pricing convention tested.

## Changes to check

- Some FX quotes, option sensitivities, historical signals, and scenario outputs can disagree with the inputs while receiving credit. Recompute the quantities from the source data and reconcile risk summaries with the reported return series.
- Option valuation uses expiry without consistently accounting for delivery and premium payment dates. State the valuation basis and check that forwards, discounting, Greeks, and hedge costs all follow the same date conventions.
- The historical simulation uses monthly average rates as if they were observable when financing was locked. Use a documented availability rule at each decision date or describe the calculation as a retrospective scenario.
- The return proxy, hedge accounting, and risk statistics depend on conventions the instructions leave open. Specify the long and short currency returns, financing accrual, leverage, roll and cost timing, quote units, and risk normalization, then reconcile the hedge cash flows to those definitions.

## Question for the owner

- The first return after a hedge roll may include a price move already used to set the forward quote. Trace each roll from quote observation to execution and first eligible return, then document the timing or revise the attribution.
