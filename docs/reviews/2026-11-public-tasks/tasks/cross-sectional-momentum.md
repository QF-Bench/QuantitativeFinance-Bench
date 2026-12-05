# cross-sectional-momentum

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/cross-sectional-momentum)

**Contributor record** — Zhikang Dong.

## What the review observed

An independent backtest reproduced the monthly returns and performance measures. The grader also accepted a return series with incorrect dates inside the sample.

## Changes to check

- The reported portfolio can match aggregate statistics while placing returns on the wrong dates or diverging from the prescribed positions. Replay the strategy from the input data and check each realized month's label and return.
