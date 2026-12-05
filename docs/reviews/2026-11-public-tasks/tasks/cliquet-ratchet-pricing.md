# cliquet-ratchet-pricing

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/cliquet-ratchet-pricing)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent calculations reproduced the forward-start period prices across the supplied configurations. The grader accepted an incorrect allocation of value across periods when the total was preserved.

## Changes to check

- A correct total cliquet value can conceal incorrect forward-start period prices. Verify each period's price and coordinates, including unique period identifiers, before reconciling the total.

## Optional improvements

- A fixed reset count corresponds to different frequencies when maturity changes. Define the input as the total number of periods and use frequency labels only when the maturity supports them.
