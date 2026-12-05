# copula-equity-fitting

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/copula-equity-fitting)

**Contributor record** — Pawel Polak (task-declared author).

## What the review observed

One input pair had negative empirical rank dependence, outside the domain of the stated positive-dependence parameter inversion. The grader also accepted information criteria inconsistent with the fits.

## Changes to check

- One date-aligned equity pair has negative rank correlation, which is incompatible with the standard positive-dependence Gumbel fit. State how each constrained family handles that case and verify the selected boundary or alternative model from the observed pair.
- Recompute the fitted log likelihoods from the supplied observations and parameters, check the parameter domains, and verify AIC and BIC. The selected families and reported tail dependence should follow from those fits.
