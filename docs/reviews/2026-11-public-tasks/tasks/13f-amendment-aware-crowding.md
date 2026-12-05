# 13f-amendment-aware-crowding

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/13f-amendment-aware-crowding)

**Contributor record** — Minxuan-Hu.

## What the review observed

The grader caught an incorrect holdings value but also rejected a correct summary after ordinary decimal rounding.

## Changes to check

- The grader rejects harmless rounding of summary ratios even when the underlying holdings agree. Use a tolerance consistent with the promised output precision for both the summary and the cross-file comparisons.
- The instructions allow more than one issuer or share-class label for the same CUSIP, but some holdings comparisons require a particular label. Check a submission that uses another label attested in the source while preserving the security identifier and holdings.
- Several definitions of turnover and portfolio overlap fit the wording and yield different results. Specify how to aggregate changes in holdings weights, measure overlap, and break ties when ranking crowded positions.
- The amendment metadata can imply different portfolios depending on which field a reader trusts. Reconcile the metadata with its source, identify any constructed fixtures, and state when an amendment replaces the earlier holdings or appends to them.
- Overlap is symmetric, so reversing both managers and their associated labels should preserve the result. Compare each pair independent of orientation while checking that each distinct pair appears once and its labels still match its members.
