# hull-white-swaption

**November audit · Changes requested.** [Reviewed task files at `1baf9f1`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks/hull-white-swaption)

**Contributor record** — PQCat.

The proposed repair corrects the boundary transition probabilities in the interest-rate tree, the calibration scaling and the curve bump used to compute DV01. The observations below cover that revision. [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## What the review observed

Independent integration reproduced the caplet and European swaption prices, but the grader accepted a figure unrelated to the requested output.

## Changes to check

- The numerical calibration results are checked, but the required figure can depict different data. Verify the plotted market and model series and their axis labels, either by rendering the validated data or by reviewing the figure.
