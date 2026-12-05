# bollinger-backtest-aapl

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/bollinger-backtest-aapl)

**Contributor record** — PQCat (GitHub account).

The proposed repair reconstructs the complete trade and daily value ledgers, including fees on a forced close, and compares the displayed equity curve with the daily values. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

An independent trading ledger reproduced the daily portfolio values and final capital, and the grader rejected a submission with an incorrect net asset value.
