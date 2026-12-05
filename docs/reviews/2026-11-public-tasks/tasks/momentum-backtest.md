# momentum-backtest

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/momentum-backtest)

**Contributor record** — PQCat (GitHub account).

The proposed repair reconstructs the order and daily value ledgers, including cash, shares and trading costs, and checks the displayed equity curve. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

An independent order-by-order ledger reproduced the daily portfolio values, final capital and closed trades, and the grader rejected an incorrect net asset value.
