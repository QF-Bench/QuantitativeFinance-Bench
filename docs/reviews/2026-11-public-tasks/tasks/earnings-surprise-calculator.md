# earnings-surprise-calculator

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/earnings-surprise-calculator)

**Contributor record** — Zhikang Dong (Dongzhikang).

## What the review observed

Independent decimal arithmetic reproduced the quarterly calculations and company summaries, yet the grader also accepted errors in required output fields.

## Changes to check

- Compare each quarterly surprise and growth figure with the matching input period, then derive the surprise classifications and company averages from those rows.
