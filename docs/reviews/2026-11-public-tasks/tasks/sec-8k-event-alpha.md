# sec-8k-event-alpha

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/sec-8k-event-alpha)

**Contributor record** — Boqin Yuan (boqiny).

## What the review observed

Reconciling the initial bond principal with the filing resolved the reference submission's partial score. The grader also accepted incorrect filing metadata, and duplicate credit could push the reward above its declared maximum.

## Changes to check

- The reference reads the total note issuance as the initial offering even though the filing says the total includes the exercised overallotment. Reconcile the initial amount, option exercise and total against the filing.
- Check that each output row identifies the correct filing, event date and liquidity bucket. Verify the base score and multipliers individually as well as the resulting signal.
- The scoring path can award credit more than once for a single checkpoint. Count each checkpoint once and verify that alternative names preserve the same final reward.
