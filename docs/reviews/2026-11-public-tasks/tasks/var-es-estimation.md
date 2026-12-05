# var-es-estimation

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/var-es-estimation)

**Contributor record** — Individual author unverified.

## What the review observed

An alternative simulation following the stated random model was rejected because an error estimate differed. The grader also accepted incorrect expected-shortfall estimates from the parametric method.

## Changes to check

- Two legitimate ways to sample the mixture use the same seed and distribution but generate different samples, and the review found a valid implementation was rejected. Specify the required draw sequence or use sampling-aware checks that accept equivalent constructions.
- Check the method estimates against the underlying distributions, then derive RMSE and the selected best methods from the submitted table. This would expose inconsistencies between the estimates and the comparison report.
