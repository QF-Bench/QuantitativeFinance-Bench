# first-passage-time

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/first-passage-time)

**Contributor record** — Polak collection (individual author unverified, PR submitted by Dongzhikang).

## What the review observed

An independent first-passage calculation showed a material difference between the unconditional mean time and the mean among paths hitting before the cutoff. The grader accepted probability and timing outputs inconsistent with that calculation.

## Changes to check

- A simulation that averages passage times only for hits before a cutoff estimates a conditional mean. Compare it with the corresponding conditional analytical quantity, or change the simulation if the intended target is the unconditional mean.
- The reported maximum relative error silently excludes some rare-barrier cases. Apply the advertised definition to all cases or document the exclusion, and show absolute sampling uncertainty where relative errors are unstable.
- The grader does not independently verify much of the probability table or its summaries. Recompute the analytical probabilities and passage times, allow for simulation uncertainty and monitoring bias, and reconcile the reported errors with the tables.
