# fama-french-factor-model-new

**November audit · Changes requested.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/fama-french-factor-model-new)

**Contributor record** — PQCat (GitHub account).

The proposed repair recomputes the full-sample and rolling factor results, including inference, sector aggregates and reported summaries. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent regression and covariance calculations reproduced the reference results, and the grader rejected an incorrect rolling beta but accepted unrelated figures.

## Changes to check

- Verify that the four required charts actually depict the validated factor, alpha, fit and rolling results. Check the plotted data and labels along with the rendered figures.
