# lob-pc-signal

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/lob-pc-signal)

**Contributor record** — xDroid (owen8877).

## What the review observed

Two standard choices for the standard deviation produced identical forecasts and information coefficients, but the grader accepted only one set of component scores.

## Changes to check

- The population and sample conventions for standardizing principal component scores yield different reported scales. Specify the intended convention or accept equivalent score scalings that produce the same forecasts.
