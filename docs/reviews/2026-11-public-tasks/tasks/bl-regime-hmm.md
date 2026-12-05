# bl-regime-hmm

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/bl-regime-hmm)

**Contributor record** — Ginkgo Gao (GinkgoGao).

## What the review observed

The grader accepted a Sharpe ratio inconsistent with annualized return and volatility. Tracing the final scoring step showed that the earlier claim that duplicate aliases could cause a valid submission to be rejected was unfounded.

## Changes to check

- Annual return, volatility and the Sharpe ratio can each pass while being inconsistent with one another. Verify their relationship under the stated convention and justify the tolerances for the chosen regime inference method.

## Withdrawn finding

- The proposed false rejection was withdrawn after testing the complete grading command. Alternate checkpoint names can still produce an inconsistent internal diagnostic, which the owner may wish to align with the recorded final reward.
