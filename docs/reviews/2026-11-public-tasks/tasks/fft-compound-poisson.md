# fft-compound-poisson

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/fft-compound-poisson)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

The grader accepted reported comparison errors and maxima with signs that were impossible under the stated error measure.

## Changes to check

- Recompute comparison errors and their maximum from the FFT and Monte Carlo output tables. Verify that these error magnitudes are finite, nonnegative and consistent with the reported summaries.

## Optional improvements

- The objective mentions a full aggregate-loss distribution, while the output contract requests only tail results and metadata. Clarify whether the full distribution should be submitted or only computed internally.
