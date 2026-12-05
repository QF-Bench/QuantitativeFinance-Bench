# mc-greek-surface-1

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/mc-greek-surface-1)

**Contributor record** — CTO Bot (recorded commit author), Dongzhikang (PR submitter). Individual author unverified.

These comments describe the version on `main` before the follow-up repair. PR #239 clarifies Greek units and theta direction, supplies the uncertainty and consistency outputs, and extends the grader to the methods, surfaces and chart. In the follow-up checks the verifier accepted three valid submissions and rejected 28 invalid controls. [Follow-up repair](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239) · [Repaired task](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/18c315b4979a0001a99b97716c765d7bcd5d528e/tasks/mc-greek-surface-1)

## What the review observed

On the original reviewed version, independent Black–Scholes calculations exposed conflicts in the Greek units and theta sign. Incorrect sensitivity surfaces and theta estimates still received full credit on that version.

## Changes to check

- The Greek units and theta sign in the instructions conflict with the reference. Specify the reporting units and time direction, then verify the analytical and finite-difference conventions against them.
- The reference omits requested uncertainty estimates and does not fully implement the stated consistency-report schema. Specify which estimates apply to each contract and method, define how unavailable values are represented, and verify all required fields.
- The grader does not establish quantitative agreement for all requested Greeks, surfaces and convergence estimates, or that the figure depicts those estimates. Check the results independently with appropriate allowance for sampling error and reconcile the consistency report and plot with the numerical output.
