# fomc-tone-event-study

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/fomc-tone-event-study)

**Contributor record** — GEM (gem-mint).

## What the review observed

Recounting the text and recomputing the sign perturbations confirmed the reported fractions and their variation across subsamples. The grader accepted inconsistent influence diagnostics. The review did not independently reconstruct the full panel.

## Changes to check

- The sign perturbations as implemented do not impose the null hypothesis needed to interpret the reported fraction as a p-value. Describe the fraction as a diagnostic or implement and verify a null-calibrated inference procedure.
- Aggregate checks can pass despite incorrect event-level and influence results. Recompute each event and diagnostic row from the input panel and verify that the reported summaries follow from those rows.

## Optional improvements

- Describe the event-study results as retrospective associations and explain the limited precision available from the small event sample.
