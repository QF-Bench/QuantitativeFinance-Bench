# digital-barrier-options

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/digital-barrier-options)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent option-pricing integrals agreed with the reference, yet the grader also accepted incorrect barrier components and gap-option prices.

## Changes to check

- Parity checks can hold even when individual prices are wrong. Compare digital, gap and barrier prices across the grid with an independent valuation, then reconcile the summaries to those prices.
