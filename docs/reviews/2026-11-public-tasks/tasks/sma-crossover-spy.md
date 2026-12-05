# sma-crossover-spy

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/sma-crossover-spy)

**Contributor record** — ke (Git display name).

## What the review observed

An independent ledger reproduced the daily portfolio values and closed trades, yet the grader accepted a submission with an incorrect net asset value and chart.

## Changes to check

- Reconstruct the trading ledger and daily net asset value from the order rules. Derive performance measures from that path and verify that the chart displays the same series with the required labels.

## Optional improvements

- Clarify whether the initial zero daily return belongs in the performance statistics, and align the reference and grader with that convention.
