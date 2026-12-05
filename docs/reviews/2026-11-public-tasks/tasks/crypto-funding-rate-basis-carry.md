# crypto-funding-rate-basis-carry

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/crypto-funding-rate-basis-carry)

**Contributor record** — Xin (Shane) Lan (xinlan-technology).

## What the review observed

The grader accepted a damaged settlement history, and an independent calculation showed that shifting the carry window changed its mean.

## Changes to check

- The reference includes the initial funding rate in cumulative carry and omits the final simulated rate. Align the observation window with the instructed post-transition settlements and recompute the return and risk summaries.
- The grader accepted changes to the cleaned funding-rate history that would alter downstream estimates. Reconstruct the observations from the raw settlements and reconcile the fitted model and summaries with that history.
- The estimator description makes an unsupported unbiasedness claim, and the wording leaves tail membership unclear. Specify the sample convention, strict tail cutoff, and result for an empty tail, then check that the reference follows them.
- An end date interpreted as midnight drops later settlements on the final day. Define both endpoints as inclusive UTC calendar dates and verify the final day's settlements are included.
