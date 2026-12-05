# creditmetrics-portfolio-var

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/creditmetrics-portfolio-var)

**Contributor record** — Polak collection (individual author unverified, PR submitted by Dongzhikang).

## What the review observed

Independent calculations showed that the two tail-loss conventions produce different results on these data. The grader rejected the conventional fractional-tail calculation and accepted category losses inconsistent with the distribution.

## Changes to check

- At a point mass in a discrete loss distribution, averaging all losses at or above VaR can differ from averaging the specified worst tail fraction. State which measure is requested and apply that convention consistently to the reference and grader.
- The current checks do not establish that the default probabilities and losses for each rating category agree with the distribution. Verify each category with suitable sampling tolerances and reconcile the summary with the detailed output.
