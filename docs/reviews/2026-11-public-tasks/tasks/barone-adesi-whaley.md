# barone-adesi-whaley

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/barone-adesi-whaley)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

An independent perpetual-put calculation contradicted the reference's limiting exercise boundary. The grader also accepted inconsistent binomial prices and comparison errors.

## Changes to check

- The stated long-maturity limit for the American put exercise boundary conflicts with the positive perpetual threshold under the given assumptions. Correct the limit and check it against a long-maturity calculation.
- Independently verify the European, American approximation and binomial prices, then reconcile the reported exercise boundaries, early-exercise premiums and comparison differences. Include agreement checks that allow equivalent numerical root solvers.
