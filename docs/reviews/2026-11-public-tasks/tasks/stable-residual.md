# stable-residual

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/stable-residual)

**Contributor record** — Mingjun Sun (mingjun-sun).

## What the review observed

The grader accepted an alternative matrix solution but penalized the specified winsorized-beta calculation, and independent checks found residual beta exposure after the final adjustment.

## Changes to check

- Portfolio projection and exposure calculations use raw formation betas where the task specifies winsorized betas. Check both calculations against the winsorized panel and reserve the documented fallback for carried holdings outside the current universe.
- Two descriptions of transaction costs differ by a factor of two. Reconcile the one-way turnover statistic with traded value on both sides and show that both descriptions give the same cost for a sample rebalance.
- The specification does not say which names participate in the turnover reprojection. State whether the projection is restricted to intermediate holdings with nonzero weight and check that other holdings retain zero weight under that rule.
- Gross leverage can reach the stated limit, while the instructions describe a strict inequality. Use an inclusive bound and check the description against realized gross exposure.

## Optional improvements

- The final turnover adjustment can reintroduce beta exposure. Describe neutrality as a property of the projected target and report the exposure of the executed holdings separately.
- The identifier column is stored in floating-point format even though the specification describes an integer type. Define identifiers by their integer values and check that equivalent storage formats produce the same ordering.
