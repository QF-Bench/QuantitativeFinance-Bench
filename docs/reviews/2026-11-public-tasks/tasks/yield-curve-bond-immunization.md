# yield-curve-bond-immunization

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/yield-curve-bond-immunization)

**Contributor record** — Jingyi Jia (Jingyi-Jia).

## What the review observed

Independent repricing found errors in the final curve that largely disappeared under consistent cubic calibration, while the grader accepted infeasible weights and inconsistent stresses.

## Changes to check

- Calibration uses linear interpolation while valuation and risk use cubic interpolation, so the curve used to price bonds may fail to reprice its own calibration instruments. Calibrate and verify the final pricing curve with the same interpolation convention, then recheck key-rate risk and the hedge.
- The floating-rate note uses a fixed coupon-frequency fraction where its contract specifies actual days on an ACT/360 basis. Recompute coupon and accrued interest from the reset rate and dated periods and reconcile clean and dirty prices.
- The PCA history includes observations after the valuation dates. Use only data available at each decision or label the comparison as retrospective and explain the factor basis used across dates.
- The hedge objective depends on undocumented units, weights, and shock definitions. State those conventions and recompute the objective from submitted holdings so alternative optimizers can be assessed on the same basis.
- Reported stresses and second-date holdings can disagree with sensitivities, portfolio constraints, and hedge accounting. Reconcile scenario results against the submitted positions and check the distinction between the original and rebalanced hedges.
