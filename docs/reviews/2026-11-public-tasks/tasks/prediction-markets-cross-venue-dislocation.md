# prediction-markets-cross-venue-dislocation

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/prediction-markets-cross-venue-dislocation)

**Contributor record** — Shenbo Xu (xushenbo).

## What the review observed

The grader caught wrong trade quantities, but a chronological cash ledger showed an entry that spent more cash than was available after funding charges.

## Changes to check

- The allocation routine can commit cash that funding charges have already consumed in the equity ledger. Use one cash balance for fees, funding, and new entries, then reconcile each trade's available cash with prior ledger events.
