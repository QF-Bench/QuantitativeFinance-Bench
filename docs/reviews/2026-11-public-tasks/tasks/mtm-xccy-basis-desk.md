# mtm-xccy-basis-desk

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/mtm-xccy-basis-desk)

**Contributor record** — Jingyi Jia (Jingyi-Jia).

## What the review observed

Independent cash-flow accounting supported the opposite principal-reset sign from the reference, but the grader penalized that correction and accepted incorrect cash-flow values.

## Changes to check

- The GBP principal-reset cash flows have the wrong sign for the receiving leg. Reconcile resets with the outstanding principal, then recompute leg values, par basis, and scenario sensitivities from the corrected cash flows.
- Instruments labeled overnight-indexed swaps are valued like single-payment deposits. Specify deposit-equivalent quotes or bootstrap the swap coupon cash flows, then calculate each repricing flag from its actual residual.
- The curve twist uses a numerical year fraction to classify tenors, which can put a one-year maturity on the wrong side of the shock. Classify by contractual tenor or anniversary and check the affected pillars on every curve.
- Submitted cash-flow amounts and discounted values can disagree with the reported legs. Reconcile each row to its economic cash flow, each leg to its rows, and each stress result to a scenario revaluation.
