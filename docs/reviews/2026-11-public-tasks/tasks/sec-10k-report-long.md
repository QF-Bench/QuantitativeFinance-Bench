# sec-10k-report-long

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/sec-10k-report-long)

**Contributor record** — xDroid (owen8877).

## What the review observed

The review reconciled the numerical fields and period differences to the filings, apart from rounding in the repurchase prices. The grader accepted materially incorrect borrowing rates.

## Changes to check

- A common numerical tolerance allows material errors in integer ages, prices and rates. Use tolerances appropriate to each quantity and verify each requested difference against the two reported periods.
- The compensation and gross-profit ratio fields leave room for economically different interpretations. Specify the annual compensation-expense measure and currency units, and define the ratio's numerator, denominator and rounding.

## Optional improvements

- The repurchase prices in the filing have finer precision than the reference retains. Preserve the reported precision or document the rounding expected in the output.
