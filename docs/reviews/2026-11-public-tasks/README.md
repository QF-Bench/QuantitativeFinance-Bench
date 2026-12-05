# Public task review comments

The November 16, 2026 AI-assisted review covered the instructions, data, reference implementation and grader for all 86 tasks listed below. The audit identified changes for 70 tasks. For the other 16, the reviewer found no material issue in the checks performed.

## How to use the comments

Find your task or contributor name in the table. Each note links to the reviewed code, describes what the review observed, and gives owners specific points to check. To respond, leave an inline PR comment on the relevant bullet. When possible, include a code link, a test result, or the financial convention you intended. Corrections to contributor attribution are welcome.

The notes cover 168 confirmed findings that called for changes. Two suspected issues need owner confirmation. The notes also include 15 optional improvements, one optional question and one withdrawn claim. A single task can have several findings.

## Which versions were reviewed

- All 86 task IDs appear on public `main` at `d2fc28b`. For 73 tasks, every file matched the November audit. [Public task directory](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks)
- For the other 13 tasks, the audit used the earlier repairs now in PR #239. Each of those notes links to the exact reviewed task and summarizes the repair. [Audit revision](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/1baf9f1f7862f39c54e0b0f0e43eebb943db5027/tasks) · [Repair PR #239](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)
- The 86 include [mc-greek-surface-1](tasks/mc-greek-surface-1.md). Its audit used the public version. Its note also identifies the later repair in #239. The 11 proposed additions in #240 were outside this inventory. [Supplemental task PR #240](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/240)

The review compared financial and numerical claims with independent calculations and exercised task graders in local containers with targeted submissions. Coverage varied by task. Historical solver runs were reused where the sources matched. The audit did not rerun a blind solver or recreate every dependency installation for every task.

## Task index

The table is sorted by recorded contributor or collection, then by task ID. Where the available record identifies only an importer, a submitter or a Git author, the attribution says so.

| Recorded contributor or collection | Task notes | Audit outcome | Reviewed source |
|---|---|---|---|
| Bo Chen (bochencs) | [fx-forward-cross-rate](tasks/fx-forward-cross-rate.md) | Changes requested | Main |
| Boqin Yuan (boqiny) | [brinson-sector-attribution](tasks/brinson-sector-attribution.md) | Changes requested | Main |
| Boqin Yuan (boqiny) | [evt-pot-var](tasks/evt-pot-var.md) | Changes requested | Main |
| Boqin Yuan (boqiny) | [sec-8k-event-alpha](tasks/sec-8k-event-alpha.md) | Changes requested | Main |
| CTO Bot (recorded commit author), Dongzhikang (PR submitter). Individual author unverified | [mc-greek-surface-1](tasks/mc-greek-surface-1.md) | Changes requested | Main |
| Fiona (liup3424) | [intraday-volume-fitting-and-execution-scheduling](tasks/intraday-volume-fitting-and-execution-scheduling.md) | Changes requested | Main |
| Foxie (foxie-huang) | [barrier-garch-var](tasks/barrier-garch-var.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang) | [cta-basel-capital](tasks/cta-basel-capital.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang) | [kelly-var-sizing](tasks/kelly-var-sizing.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang, introducing Git author) | [regime-cta-vol-target](tasks/regime-cta-vol-target.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang) | [regime-riskparity-cvar](tasks/regime-riskparity-cvar.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang) | [sentiment-factor-alpha](tasks/sentiment-factor-alpha.md) | No material issue found in scope | Proposed fixes in #239 |
| Foxie (foxie-huang) | [structured-note-risk](tasks/structured-note-risk.md) | No material issue found in scope | Proposed fixes in #239 |
| GEM (gem-mint) | [fomc-tone-event-study](tasks/fomc-tone-event-study.md) | Changes requested | Main |
| Ginkgo Gao (GinkgoGao) | [alpha-hedge-strategy](tasks/alpha-hedge-strategy.md) | Changes requested | Main |
| Ginkgo Gao (GinkgoGao) | [bl-regime-hmm](tasks/bl-regime-hmm.md) | Changes requested | Main |
| Hanwen (Hudson) Xing (harvenstar) | [dcc-garch-portfolio-var](tasks/dcc-garch-portfolio-var.md) | Changes requested | Main |
| Hanwen (Hudson) Xing (harvenstar) | [event-study-earnings](tasks/event-study-earnings.md) | Changes requested | Main |
| Hanwen (Hudson) Xing (harvenstar) | [yield-curve-bootstrap-immunization](tasks/yield-curve-bootstrap-immunization.md) | Changes requested | Main |
| Individual author unverified | [cir-bond-pricing](tasks/cir-bond-pricing.md) | Changes requested | Main |
| Individual author unverified (imported by Zhikang Dong) | [implied-vol-approximations](tasks/implied-vol-approximations.md) | Changes requested | Main |
| Individual author unverified | [var-es-estimation](tasks/var-es-estimation.md) | Changes requested | Main |
| Jacqueline J. PANG (pangjacque) | [credit-migration-matrix](tasks/credit-migration-matrix.md) | Changes requested | Main |
| Jacqueline J. PANG (pangjacque) | [credit-portfolio-var-cvar](tasks/credit-portfolio-var-cvar.md) | Changes requested | Main |
| Jingyi Jia (introducing Git author) | [fx-carry-forward-hedge](tasks/fx-carry-forward-hedge.md) | Changes requested | Main |
| Jingyi Jia (Jingyi-Jia) | [localvol-barrier](tasks/localvol-barrier.md) | Changes requested | Main |
| Jingyi Jia (Jingyi-Jia) | [mtm-xccy-basis-desk](tasks/mtm-xccy-basis-desk.md) | Changes requested | Main |
| Jingyi Jia (Jingyi-Jia) | [yield-curve-bond-immunization](tasks/yield-curve-bond-immunization.md) | Changes requested | Main |
| Johnny (introducing Git author) | [ipca-latent-factors](tasks/ipca-latent-factors.md) | Changes requested | Main |
| Julien Yu (yyu56253) | [delta-hedging-pnl-simulation](tasks/delta-hedging-pnl-simulation.md) | No material issue found in scope | Main |
| Julien Yu (yyu56253) | [realized-vol-estimators](tasks/realized-vol-estimators.md) | No material issue found in scope | Main |
| Julien Yu (yyu56253) | [variance-swap-replication](tasks/variance-swap-replication.md) | Changes requested | Main |
| ke (Git display name) | [sma-crossover-spy](tasks/sma-crossover-spy.md) | Changes requested | Main |
| Mingjun Sun | [double-sort](tasks/double-sort.md) | Changes requested | Main |
| Mingjun Sun | [residual-momentum](tasks/residual-momentum.md) | No material issue found in scope | Main |
| Mingjun Sun (mingjun-sun) | [stable-residual](tasks/stable-residual.md) | Changes requested | Main |
| Minxuan-Hu | [13f-amendment-aware-crowding](tasks/13f-amendment-aware-crowding.md) | Changes requested | Main |
| Minxuan-Hu (introducing Git author) | [etf-overlap-redemption-pressure](tasks/etf-overlap-redemption-pressure.md) | Changes requested | Main |
| Minxuan-Hu (introducing Git author) | [form4-cross-sectional-sale-pressure](tasks/form4-cross-sectional-sale-pressure.md) | Changes requested | Main |
| Pawel Polak (task-declared author) | [copula-equity-fitting](tasks/copula-equity-fitting.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [asian-option-levy-curran](tasks/asian-option-levy-curran.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [barone-adesi-whaley](tasks/barone-adesi-whaley.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [bs-greeks-pde](tasks/bs-greeks-pde.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [cliquet-ratchet-pricing](tasks/cliquet-ratchet-pricing.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [compound-option-geske](tasks/compound-option-geske.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [copula-sampling-rank-correlation](tasks/copula-sampling-rank-correlation.md) | Changes requested | Main |
| Polak collection (individual author unverified, PR submitted by Dongzhikang) | [creditmetrics-portfolio-var](tasks/creditmetrics-portfolio-var.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [digital-barrier-options](tasks/digital-barrier-options.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [dupire-local-vol](tasks/dupire-local-vol.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [fft-compound-poisson](tasks/fft-compound-poisson.md) | Changes requested | Main |
| Polak collection (individual author unverified, PR submitted by Dongzhikang) | [first-passage-time](tasks/first-passage-time.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [geometric-mean-reverting-jd](tasks/geometric-mean-reverting-jd.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [lookback-options](tasks/lookback-options.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [merton-jump-diffusion](tasks/merton-jump-diffusion.md) | Changes requested | Main |
| Polak collection (individual author unverified, imported by Dongzhikang) | [ohlc-realized-vol-estimators](tasks/ohlc-realized-vol-estimators.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [ou-jump-commodity](tasks/ou-jump-commodity.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [smith-tail-index](tasks/smith-tail-index.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [spread-option-kirk-margrabe](tasks/spread-option-kirk-margrabe.md) | Changes requested | Main |
| Polak collection (individual author unverified) | [standard-var-methods](tasks/standard-var-methods.md) | Changes requested | Main |
| PQCat (GitHub account) | [american-option-fd-new](tasks/american-option-fd-new.md) | Changes requested | Proposed fixes in #239 |
| PQCat (GitHub account) | [bollinger-backtest-aapl](tasks/bollinger-backtest-aapl.md) | No material issue found in scope | Proposed fixes in #239 |
| PQCat (GitHub account) | [fama-french-factor-model-new](tasks/fama-french-factor-model-new.md) | Changes requested | Proposed fixes in #239 |
| PQCat | [hull-white-swaption](tasks/hull-white-swaption.md) | Changes requested | Proposed fixes in #239 |
| PQCat (GitHub account) | [momentum-backtest](tasks/momentum-backtest.md) | No material issue found in scope | Proposed fixes in #239 |
| PQCat | [stochvol-implied-surface-new](tasks/stochvol-implied-surface-new.md) | Changes requested | Proposed fixes in #239 |
| Shenbo Xu (xushenbo) | [multimodal-alpha-fusion-edgar-cot-gdelt](tasks/multimodal-alpha-fusion-edgar-cot-gdelt.md) | Changes requested | Main |
| Shenbo Xu (xushenbo) | [prediction-markets-cross-venue-dislocation](tasks/prediction-markets-cross-venue-dislocation.md) | Changes requested | Main |
| Wenqi Shi (wshi83) | [credit-spread-decomposition](tasks/credit-spread-decomposition.md) | Changes requested | Main |
| Wenqi Shi | [yield-curve-pca-dynamics](tasks/yield-curve-pca-dynamics.md) | Changes requested | Main |
| xDroid (owen8877) | [lob-pc-signal](tasks/lob-pc-signal.md) | Changes requested | Main |
| xDroid (owen8877) | [polars-api-migration](tasks/polars-api-migration.md) | Changes requested | Main |
| xDroid (owen8877) | [sec-10k-report-long](tasks/sec-10k-report-long.md) | Changes requested | Main |
| Xin (Shane) Lan (xinlan-technology) | [crypto-funding-rate-basis-carry](tasks/crypto-funding-rate-basis-carry.md) | Changes requested | Main |
| Xin (Shane) Lan (xinlan-technology) | [etf-cross-asset-lead-lag](tasks/etf-cross-asset-lead-lag.md) | Changes requested | Main |
| Xin Lan (xinlan-technology) | [cme-hdd-option-pricing](tasks/cme-hdd-option-pricing.md) | Changes requested | Main |
| Yang Zhao (Runder-sun) | [binance-btc-participation-tca](tasks/binance-btc-participation-tca.md) | No material issue found in scope | Main |
| Yang Zhao (Runder-sun) | [option-put-call-parity-forward-audit](tasks/option-put-call-parity-forward-audit.md) | No material issue found in scope | Main |
| Youting Wang (YoutingWang) | [ewma-portfolio-risk-decomposition](tasks/ewma-portfolio-risk-decomposition.md) | No material issue found in scope | Main |
| Youting Wang (YoutingWang) | [historical-var-data-prep](tasks/historical-var-data-prep.md) | No material issue found in scope | Main |
| Youting Wang (YoutingWang) | [swap-curve-bootstrap-ois](tasks/swap-curve-bootstrap-ois.md) | Changes requested | Main |
| Zhikang Dong (Dongzhikang) | [corporate-action-adjustment](tasks/corporate-action-adjustment.md) | Changes requested | Main |
| Zhikang Dong | [cross-sectional-momentum](tasks/cross-sectional-momentum.md) | Changes requested | Main |
| Zhikang Dong (Dongzhikang) | [earnings-surprise-calculator](tasks/earnings-surprise-calculator.md) | Changes requested | Main |
| Zhikang Dong (Dongzhikang) | [interest-rate-cap-floor](tasks/interest-rate-cap-floor.md) | Changes requested | Main |
| Zhikang Dong (Dongzhikang) | [pca-factor-portfolio](tasks/pca-factor-portfolio.md) | Changes requested | Main |
| Zhikang Dong (Dongzhikang) | [zero-coupon-bootstrapping](tasks/zero-coupon-bootstrapping.md) | Changes requested | Main |
