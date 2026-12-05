# cta-basel-capital

**November audit · No material issue found in scope.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/cta-basel-capital)

**Contributor record** — Foxie (foxie-huang).

The proposed repair aligns the GARCH fit, trading dates and search across stress windows, and identifies the capital calculation as a Basel-inspired proxy. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

An independent search across the stress windows reproduced stressed VaR and capital, and the grader penalized an incorrect time scaling.
