# option-put-call-parity-forward-audit

**November audit · No material issue found in scope.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/option-put-call-parity-forward-audit)

**Contributor record** — Yang Zhao (Runder-sun).

## What the review observed

The review reconstructed the eligible quote pairs, synthetic forwards, implied carry and parity violations. The grader accepted the reconstruction and rejected an incorrect forward bid.

## Optional improvements

- State the exercise, settlement and continuous-yield assumptions behind the parity comparison. Describe the inferred borrow quantity as a model-implied carry residual.
- Consider accepting JSON objects with equivalent keys and values in any order while retaining the CSV layout specified for downstream use.
