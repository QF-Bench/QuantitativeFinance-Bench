# swap-curve-bootstrap-ois

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/swap-curve-bootstrap-ois)

**Contributor record** — Youting Wang (YoutingWang).

## What the review observed

Independent repricing confirmed the reference curve and the quoted instruments, yet the grader also accepted discount factors and quote residuals inconsistent with that curve.

## Changes to check

- Use the submitted curves to reprice every original instrument and reconstruct the forward rates and swap risks. Compare actual repricing residuals with the stated tolerance.
