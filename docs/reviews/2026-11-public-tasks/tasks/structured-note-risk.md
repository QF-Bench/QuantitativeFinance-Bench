# structured-note-risk

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/structured-note-risk)

**Contributor record** — Foxie (foxie-huang).

The proposed repair corrects the expected-shortfall calculation and aligns the conditional and unconditional risk calculations with their scoring checks. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent calculations reproduced note pricing, tail risk, sensitivities, and break-even results, and the grader penalized a scaling error in expected shortfall.
