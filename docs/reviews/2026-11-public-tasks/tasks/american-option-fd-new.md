# american-option-fd-new

**November audit · Changes requested.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/american-option-fd-new)

**Contributor record** — PQCat (GitHub account).

The proposed repair corrects finite-difference boundaries around dividend and exercise events and aligns the reported exercise boundary with the plotted curve. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

The grader detected an incorrect grid value and accepted equivalent formatting. Visual inspection confirmed that the reference chart showed the exercise boundary, but the grader also accepted an unrelated figure.

## Changes to check

- The figure checks establish that the image is readable, but do not establish that it plots the exercise boundary. Compare the plotted curve and axes with the submitted boundary data, allowing different visual styles.
