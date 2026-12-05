# kelly-var-sizing

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/kelly-var-sizing)

**Contributor record** — Foxie (foxie-huang).

The proposed repair includes income or borrowing on the residual cash position and reconciles the reported returns and risk measures to the simulated paths. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent sizing calculations reproduced all four wealth paths using common draws, and the grader detected a simulated return that omitted cash financing.
