# pca-factor-portfolio

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/pca-factor-portfolio)

**Contributor record** — Zhikang Dong (Dongzhikang).

## What the review observed

An independent factor decomposition and hedge calculation confirmed the neutral portfolio exposures, yet the grader also accepted incorrect factor loadings.

## Changes to check

- Check the PCA spectrum and subspace, factor exposures, hedge weights and realized performance. Accept equivalent component signs while checking that the resulting hedge satisfies the stated exposure constraints.
- The instructions request a variance-reduction statistic that the output schema omits and describe it as R². Give the statistic a clear name and include it in the schema and grader, or remove it from the required deliverables.
