# intraday-volume-fitting-and-execution-scheduling

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/intraday-volume-fitting-and-execution-scheduling)

**Contributor record** — Fiona (liup3424).

## What the review observed

Independent volume profiles reproduced the selected model and the execution schedule, yet the grader accepted a submission whose scores ranked a different model first.

## Changes to check

- The model-selection check can accept a reported winner whose submitted score is below another model's score. Derive the winner from the submitted scores using the stated tie-break and calibrate score tolerances against independently reproduced results.
