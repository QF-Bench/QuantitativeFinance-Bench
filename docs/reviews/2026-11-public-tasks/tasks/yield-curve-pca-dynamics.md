# yield-curve-pca-dynamics

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/yield-curve-pca-dynamics)

**Contributor record** — Wenqi Shi.

## What the review observed

Independent principal-component and curve fits agreed with the reference. The grader rejected an equally valid maximum-spread date and accepted loading and fit-error results that contradicted the yield data.

## Changes to check

- The current checks do not establish that the full PCA loading vector or the reported Nelson–Siegel fit errors match the yield data. Verify the loading's normalization, orientation and eigenvector relation, and recompute each fit error from the fitted curve.
- More than one date attains the maximum spread at the precision of the supplied data. Specify the tie-break rule or accept any date attaining that maximum.
