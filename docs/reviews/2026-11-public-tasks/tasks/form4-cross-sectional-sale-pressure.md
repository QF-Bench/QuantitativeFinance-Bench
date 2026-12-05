# form4-cross-sectional-sale-pressure

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/form4-cross-sectional-sale-pressure)

**Contributor record** — Minxuan-Hu (introducing Git author).

## What the review observed

The review independently aggregated sales from the XML, and the grader penalized incorrect sale quantities while accepting a valid change in row order.

## Changes to check

- The composite scores are graded numerically, but the instructions omit the weights, scaling, and component definitions. Specify them so an independent implementation can reproduce the scores from the filings.
- Starting inventories, sale windows, and price-band widths admit different readings. Define when a seller's inventory is measured, which sales enter the filing rollforward, how entity-day inventories aggregate, and which denominator sets the relative price-band width.
- Entity names containing commas and equivalent ownership-footnote identifiers can be misread during grading. Parse structured name lists before applying delimiter rules and compare footnote references in a common representation.
- The grader treats transaction identifier order as economic chronology. Derive chronology from the filing dates and reported balance changes, then verify that changing otherwise valid unique identifiers preserves the result.
- The absolute tolerance on pressure ratios is large enough to erase meaningful positive sales relative to float or shares outstanding. Set field-specific tolerances that respect the declared precision and distinguish small exposures from zero.
- The ownership schema leaves readers guessing which entity fields contain a count and which contain names. Specify the distinct-seller count and the representation of static holder names in both the tabular and JSON outputs.

## Optional question for the owner

- One withholding event appears inconsistent with the reported static direct holding. Check the source filing before proposing a change, particularly whether the discrepancy affects any required seller or holding result.
