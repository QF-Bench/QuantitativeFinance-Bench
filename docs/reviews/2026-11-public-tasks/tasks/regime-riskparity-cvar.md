# regime-riskparity-cvar

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/regime-riskparity-cvar)

**Contributor record** — Foxie (foxie-huang).

The proposed repair specifies the initial weights, regime windows, cash treatment and month-end rebalancing, and reconciles the regime counts. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent filtering and rolling-window calculations reproduced the risk and performance outputs, and the grader penalized an incorrect low-regime tail estimate.
