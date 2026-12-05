# stochvol-implied-surface-new

**November audit · Changes requested.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/stochvol-implied-surface-new)

**Contributor record** — PQCat.

The proposed repair specifies how to select between the integration methods and identifies the Dupire output as a coarse-grid diagnostic with limited accuracy in the wings. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent integration reproduced the option prices and local-volatility diagnostics, but the grader also accepted unrelated figures in place of the requested plots.

## Changes to check

- The required figures are assessed for presence without establishing that their axes and plotted values match the numerical surfaces. Verify the figures against those surfaces or render them directly from validated data.
