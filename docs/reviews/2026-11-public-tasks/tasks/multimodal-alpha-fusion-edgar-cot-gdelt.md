# multimodal-alpha-fusion-edgar-cot-gdelt

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/multimodal-alpha-fusion-edgar-cot-gdelt)

**Contributor record** — Shenbo Xu (xushenbo).

## What the review observed

A date-by-date check found returns used before their realization, and the grader penalized the instructed conviction formula while accepting errors elsewhere in the outputs.

## Changes to check

- The reference rescales the sigmoid used for conviction, contrary to the stated transformation. Apply the documented transformation and propagate the change through signals, weights, and performance measures.
- Some forward returns enter the training history before their exit dates. Use only realized returns at each decision and clarify whether compounding overlapping horizons represents a trading strategy or a fixed-window diagnostic.
- Many committee, process, and modality outputs can disagree with inputs or each other while earning credit. Validate rows and joins across the output files, then recompute selections, ranks, and headline results.
- Exact results depend on constraints in the mean-reversion fit, variance floors, and parameter counts that the instructions do not specify. Document these choices and check that a separate implementation can reproduce the reported estimates.
