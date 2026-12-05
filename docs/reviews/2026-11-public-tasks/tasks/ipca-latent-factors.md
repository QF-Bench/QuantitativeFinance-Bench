# ipca-latent-factors

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/ipca-latent-factors)

**Contributor record** — Johnny (introducing Git author).

## What the review observed

Independent calculations disagreed with the reported GRS statistic and p-value, and the grader accepted invalid iteration counts and inconsistent factor shares.

## Changes to check

- Equivalent IPCA fits can have different factor scales, and the stated eigendecomposition does not fix this ambiguity. Specify an identifying normalization or a reproducible initialization and fitting procedure, and check independently fitted solutions under that convention.
- Diagonalizing an uncentered second moment does not establish zero centered covariance. Either describe the resulting orthogonality and shares in second-moment terms or center the factors before computing covariance-based diagnostics.
- The covariance denominators and prefactor in the GRS test use different conventions. Recompute the statistic and p-value with consistent normalization and qualify inference when the latent factors are estimated on the same sample.
- Scalar tolerances let invalid iteration counts and incompatible factor shares pass. Check the permitted count range, the total and ordering of shares, and their consistency with the fitted factor normalization.
