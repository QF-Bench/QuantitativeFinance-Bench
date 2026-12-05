# sentiment-factor-alpha

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/sentiment-factor-alpha)

**Contributor record** — Foxie (foxie-huang).

The proposed repair corrects the regression intercept uncertainty, sentiment aggregation and initial wealth used to measure drawdown. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent sentiment, information-coefficient, portfolio, and regression results matched, and the grader detected an incorrect alpha significance statistic.
