# spread-option-kirk-margrabe

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/spread-option-kirk-margrabe)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

The grader accepted spread-option prices that did not reflect the requested surface. The reference's Monte Carlo validation flag also used a different criterion from the one stated in the instructions.

## Changes to check

- The current checks do not establish that the spread-option prices follow from the supplied inputs. Independently check calibration, analytic prices across strikes and correlations, and Monte Carlo agreement within sampling uncertainty.
- The reference applies a separate error limit at each grid point, while the instructions compare the maximum pricing error with a limit based on the maximum standard error. Use the stated rule for the reported flag and test a case where the two interpretations differ.
