# dupire-local-vol

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/dupire-local-vol)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent numerical derivatives exposed missing smile terms, and the grader accepted a local-volatility surface inconsistent with the supplied market data.

## Changes to check

- The reported market local volatility does not follow from the fitted SVI call-price surface. Compute the smile and time derivatives from one consistent surface at fixed strike, state where those derivatives are supported, and compare them with independent numerical derivatives.
- The flat-volatility diagnostic bypasses the Dupire calculation, and the at-the-money summary can report implied volatility from the wrong tenor. Run the synthetic prices through the same calculation as market data and trace the summary to the computed cell nearest the requested maturity.
- The grader can accept prices, SVI fits, and local volatilities that disagree with the supplied quotes or with each other. Reprice the inputs from the submitted fit, cross-check the resulting derivatives and diagnostics, and allow alternative fits that meet the stated accuracy and admissibility conditions.
- The pricing reference takes the last close in the file, which need not be the spot price on the valuation date. Use the close for the specified date and state the maturity convention used with it.
- A fit to quoted volatilities does not establish that the fitted surface has valid density or calendar behavior. Define the strike and expiry domain being claimed and verify both no-arbitrage conditions there alongside fit accuracy.
- The grader places bounds on individual SVI parameters that can reject admissible fits, including flat smiles and exact fits. Judge total variance, density, calendar consistency, and fit quality over the declared domain, and test both valid boundary cases and genuinely invalid fits.
- Duplicate quotes can inflate the eligible strike count and produce repeated output rows. State how to combine duplicates, require distinct eligible strikes and unique grid keys, and identify the price proxy actually supplied.
- Equivalent call and put labels can be rejected, while a put premium and its parity-converted call premium have different meanings. Accept unambiguous label variants and check the original quote type, premium basis, and put–call parity together.
