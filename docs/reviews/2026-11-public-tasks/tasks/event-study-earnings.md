# event-study-earnings

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/event-study-earnings)

**Contributor record** — Hanwen (Hudson) Xing (harvenstar).

## What the review observed

Independent calculations reproduced the event regressions and abnormal returns, but the grader accepted returns and cumulative summaries inconsistent with those calculations.

## Changes to check

- Internally consistent event summaries need not agree with the underlying return data. Reconstruct the eligible events, fitted returns and abnormal returns from the inputs, then reconcile the aggregated returns and test statistics.
- The written Kolari–Pynnönen adjustment omits part of the multiplier applied by the reference. Specify the complete intended adjustment and confirm that its correlation convention matches the implementation.

## Question for the owner

- The instructions name a Corrado rank test without defining the variance and aggregation convention completely. Compare the implemented statistic with the cited definition before deciding whether the formula needs to change.
