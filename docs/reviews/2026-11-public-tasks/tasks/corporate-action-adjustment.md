# corporate-action-adjustment

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/corporate-action-adjustment)

**Contributor record** — Zhikang Dong (Dongzhikang).

## What the review observed

Independent accounting found a discrepancy in dividends per original share, and the grader accepted incorrect adjusted prices and volumes.

## Changes to check

- The dividend adjustment is an approximation, and a sum of cash dividends across a split changes meaning with the share basis. Label the approximation and the basis of the dividend total, or check both against an exact reinvestment calculation if that is the objective.
- Replay each dividend and split from the corporate-action ledger. Compare the full adjusted price and volume series, including the trading dates on either side of each event.
