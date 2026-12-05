# credit-migration-matrix

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/credit-migration-matrix)

**Contributor record** — Jacqueline J. PANG (pangjacque).

## What the review observed

Independent calculations checked pooling, transition powers, and expected counts, but the grader accepted a transition-deviation table with the direction of change reversed.

## Changes to check

- Comparing transition rates across cohorts tests transition homogeneity. Use that interpretation throughout and identify the Markov assumption separately when projecting with matrix powers.
- The treatment of sparse transition counts does not establish that the chi-square approximation is reliable, especially when issuers repeat. Explain the limitations of the reported p-values or calibrate the test under a null model that reflects the data.
- The checks allow transition estimates, deviations and significance results that disagree with the supplied counts. Independently reconstruct the tables and multiyear default probabilities, with allowances for the requested rounding.
