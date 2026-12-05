# brinson-sector-attribution

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/brinson-sector-attribution)

**Contributor record** — Boqin Yuan (boqiny).

## What the review observed

An independent portfolio ledger reproduced the reference attribution, yet the grader also accepted incorrect sector histories and portfolio weights.

## Changes to check

- A correct overall attribution can hide incorrect sector contributions or weights. Reconstruct monthly sector effects and drifted holding weights from the original prices and portfolio weights, then reconcile them with the totals.
