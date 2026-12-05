# interest-rate-cap-floor

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/interest-rate-cap-floor)

**Contributor record** — Zhikang Dong (Dongzhikang).

## What the review observed

Independent Black-model calculations reproduced the cap, floor and swap values, yet the grader also accepted incorrect floorlet prices.

## Changes to check

- Verify each caplet and floorlet using its fixing and payment dates. Reconcile the period prices with the aggregates and check cap–floor parity against an independently valued swap.
