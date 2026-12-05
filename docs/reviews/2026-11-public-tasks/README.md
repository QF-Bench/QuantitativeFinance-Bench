# Review comments for 72 public QF-Bench tasks

This collection shares the November 16, 2026 AI-assisted review for 72 public tasks. The 14 public tasks covered by the separate PQCat/Foxie repair PR are excluded. The audit identified changes for 65 of the tasks listed here. For the remaining seven, it found no material issue within the checks performed. [Separate 14-task repair PR](https://github.com/QF-Bench/QuantitativeFinance-Bench/pull/239)

## How to use the comments

Find your task or contributor name in the table. Each note links to the reviewed code, describes what the review observed, and gives owners specific points to check. To respond, leave an inline PR comment on the relevant bullet. When possible, include a code link, a test result, or the financial convention you intended. Corrections to contributor attribution are welcome.

The notes contain 161 confirmed findings that called for changes and two suspected issues for owners to confirm. They also record 15 optional improvements, one optional question and one withdrawn claim. A task can have several findings.

## Reviewed versions

All 72 task directories match the versions on public `main` at `d2fc28b`, file for file. The review compared financial and numerical claims with independent calculations and exercised task graders in local containers with targeted submissions. Coverage varied by task. The audit reused historical solver runs where the sources matched. [Public task directory at the reviewed revision](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks)

## Task index

The table is sorted by recorded contributor or collection, then by task ID. Where the available record identifies only an importer, a submitter or a Git author, the attribution says so.

| Recorded contributor or collection | Task notes | Audit outcome |
|---|---|---|
| Bo Chen (bochencs) | [fx-forward-cross-rate](tasks/fx-forward-cross-rate.md) | Changes requested |
| Boqin Yuan (boqiny) | [brinson-sector-attribution](tasks/brinson-sector-attribution.md) | Changes requested |
| Boqin Yuan (boqiny) | [evt-pot-var](tasks/evt-pot-var.md) | Changes requested |
| Boqin Yuan (boqiny) | [sec-8k-event-alpha](tasks/sec-8k-event-alpha.md) | Changes requested |
| Fiona (liup3424) | [intraday-volume-fitting-and-execution-scheduling](tasks/intraday-volume-fitting-and-execution-scheduling.md) | Changes requested |
| GEM (gem-mint) | [fomc-tone-event-study](tasks/fomc-tone-event-study.md) | Changes requested |
| Ginkgo Gao (GinkgoGao) | [alpha-hedge-strategy](tasks/alpha-hedge-strategy.md) | Changes requested |
| Ginkgo Gao (GinkgoGao) | [bl-regime-hmm](tasks/bl-regime-hmm.md) | Changes requested |
| Hanwen (Hudson) Xing (harvenstar) | [dcc-garch-portfolio-var](tasks/dcc-garch-portfolio-var.md) | Changes requested |
| Hanwen (Hudson) Xing (harvenstar) | [event-study-earnings](tasks/event-study-earnings.md) | Changes requested |
| Hanwen (Hudson) Xing (harvenstar) | [yield-curve-bootstrap-immunization](tasks/yield-curve-bootstrap-immunization.md) | Changes requested |
| Individual author unverified | [cir-bond-pricing](tasks/cir-bond-pricing.md) | Changes requested |
| Individual author unverified (imported by Zhikang Dong) | [implied-vol-approximations](tasks/implied-vol-approximations.md) | Changes requested |
| Individual author unverified | [var-es-estimation](tasks/var-es-estimation.md) | Changes requested |
| Jacqueline J. PANG (pangjacque) | [credit-migration-matrix](tasks/credit-migration-matrix.md) | Changes requested |
| Jacqueline J. PANG (pangjacque) | [credit-portfolio-var-cvar](tasks/credit-portfolio-var-cvar.md) | Changes requested |
| Jingyi Jia (introducing Git author) | [fx-carry-forward-hedge](tasks/fx-carry-forward-hedge.md) | Changes requested |
| Jingyi Jia (Jingyi-Jia) | [localvol-barrier](tasks/localvol-barrier.md) | Changes requested |
| Jingyi Jia (Jingyi-Jia) | [mtm-xccy-basis-desk](tasks/mtm-xccy-basis-desk.md) | Changes requested |
| Jingyi Jia (Jingyi-Jia) | [yield-curve-bond-immunization](tasks/yield-curve-bond-immunization.md) | Changes requested |
| Johnny (introducing Git author) | [ipca-latent-factors](tasks/ipca-latent-factors.md) | Changes requested |
| Julien Yu (yyu56253) | [delta-hedging-pnl-simulation](tasks/delta-hedging-pnl-simulation.md) | No material issue found in scope |
| Julien Yu (yyu56253) | [realized-vol-estimators](tasks/realized-vol-estimators.md) | No material issue found in scope |
| Julien Yu (yyu56253) | [variance-swap-replication](tasks/variance-swap-replication.md) | Changes requested |
| ke (Git display name) | [sma-crossover-spy](tasks/sma-crossover-spy.md) | Changes requested |
| Mingjun Sun | [double-sort](tasks/double-sort.md) | Changes requested |
| Mingjun Sun | [residual-momentum](tasks/residual-momentum.md) | No material issue found in scope |
| Mingjun Sun (mingjun-sun) | [stable-residual](tasks/stable-residual.md) | Changes requested |
| Minxuan-Hu | [13f-amendment-aware-crowding](tasks/13f-amendment-aware-crowding.md) | Changes requested |
| Minxuan-Hu (introducing Git author) | [etf-overlap-redemption-pressure](tasks/etf-overlap-redemption-pressure.md) | Changes requested |
| Minxuan-Hu (introducing Git author) | [form4-cross-sectional-sale-pressure](tasks/form4-cross-sectional-sale-pressure.md) | Changes requested |
| Pawel Polak (task-declared author) | [copula-equity-fitting](tasks/copula-equity-fitting.md) | Changes requested |
| Polak collection (individual author unverified) | [asian-option-levy-curran](tasks/asian-option-levy-curran.md) | Changes requested |
| Polak collection (individual author unverified) | [barone-adesi-whaley](tasks/barone-adesi-whaley.md) | Changes requested |
| Polak collection (individual author unverified) | [bs-greeks-pde](tasks/bs-greeks-pde.md) | Changes requested |
| Polak collection (individual author unverified) | [cliquet-ratchet-pricing](tasks/cliquet-ratchet-pricing.md) | Changes requested |
| Polak collection (individual author unverified) | [compound-option-geske](tasks/compound-option-geske.md) | Changes requested |
| Polak collection (individual author unverified) | [copula-sampling-rank-correlation](tasks/copula-sampling-rank-correlation.md) | Changes requested |
| Polak collection (individual author unverified, PR submitted by Dongzhikang) | [creditmetrics-portfolio-var](tasks/creditmetrics-portfolio-var.md) | Changes requested |
| Polak collection (individual author unverified) | [digital-barrier-options](tasks/digital-barrier-options.md) | Changes requested |
| Polak collection (individual author unverified) | [dupire-local-vol](tasks/dupire-local-vol.md) | Changes requested |
| Polak collection (individual author unverified) | [fft-compound-poisson](tasks/fft-compound-poisson.md) | Changes requested |
| Polak collection (individual author unverified, PR submitted by Dongzhikang) | [first-passage-time](tasks/first-passage-time.md) | Changes requested |
| Polak collection (individual author unverified) | [geometric-mean-reverting-jd](tasks/geometric-mean-reverting-jd.md) | Changes requested |
| Polak collection (individual author unverified) | [lookback-options](tasks/lookback-options.md) | Changes requested |
| Polak collection (individual author unverified) | [merton-jump-diffusion](tasks/merton-jump-diffusion.md) | Changes requested |
| Polak collection (individual author unverified, imported by Dongzhikang) | [ohlc-realized-vol-estimators](tasks/ohlc-realized-vol-estimators.md) | Changes requested |
| Polak collection (individual author unverified) | [ou-jump-commodity](tasks/ou-jump-commodity.md) | Changes requested |
| Polak collection (individual author unverified) | [smith-tail-index](tasks/smith-tail-index.md) | Changes requested |
| Polak collection (individual author unverified) | [spread-option-kirk-margrabe](tasks/spread-option-kirk-margrabe.md) | Changes requested |
| Polak collection (individual author unverified) | [standard-var-methods](tasks/standard-var-methods.md) | Changes requested |
| Shenbo Xu (xushenbo) | [multimodal-alpha-fusion-edgar-cot-gdelt](tasks/multimodal-alpha-fusion-edgar-cot-gdelt.md) | Changes requested |
| Shenbo Xu (xushenbo) | [prediction-markets-cross-venue-dislocation](tasks/prediction-markets-cross-venue-dislocation.md) | Changes requested |
| Wenqi Shi (wshi83) | [credit-spread-decomposition](tasks/credit-spread-decomposition.md) | Changes requested |
| Wenqi Shi | [yield-curve-pca-dynamics](tasks/yield-curve-pca-dynamics.md) | Changes requested |
| xDroid (owen8877) | [lob-pc-signal](tasks/lob-pc-signal.md) | Changes requested |
| xDroid (owen8877) | [polars-api-migration](tasks/polars-api-migration.md) | Changes requested |
| xDroid (owen8877) | [sec-10k-report-long](tasks/sec-10k-report-long.md) | Changes requested |
| Xin (Shane) Lan (xinlan-technology) | [crypto-funding-rate-basis-carry](tasks/crypto-funding-rate-basis-carry.md) | Changes requested |
| Xin (Shane) Lan (xinlan-technology) | [etf-cross-asset-lead-lag](tasks/etf-cross-asset-lead-lag.md) | Changes requested |
| Xin Lan (xinlan-technology) | [cme-hdd-option-pricing](tasks/cme-hdd-option-pricing.md) | Changes requested |
| Yang Zhao (Runder-sun) | [binance-btc-participation-tca](tasks/binance-btc-participation-tca.md) | No material issue found in scope |
| Yang Zhao (Runder-sun) | [option-put-call-parity-forward-audit](tasks/option-put-call-parity-forward-audit.md) | No material issue found in scope |
| Youting Wang (YoutingWang) | [ewma-portfolio-risk-decomposition](tasks/ewma-portfolio-risk-decomposition.md) | No material issue found in scope |
| Youting Wang (YoutingWang) | [historical-var-data-prep](tasks/historical-var-data-prep.md) | No material issue found in scope |
| Youting Wang (YoutingWang) | [swap-curve-bootstrap-ois](tasks/swap-curve-bootstrap-ois.md) | Changes requested |
| Zhikang Dong (Dongzhikang) | [corporate-action-adjustment](tasks/corporate-action-adjustment.md) | Changes requested |
| Zhikang Dong | [cross-sectional-momentum](tasks/cross-sectional-momentum.md) | Changes requested |
| Zhikang Dong (Dongzhikang) | [earnings-surprise-calculator](tasks/earnings-surprise-calculator.md) | Changes requested |
| Zhikang Dong (Dongzhikang) | [interest-rate-cap-floor](tasks/interest-rate-cap-floor.md) | Changes requested |
| Zhikang Dong (Dongzhikang) | [pca-factor-portfolio](tasks/pca-factor-portfolio.md) | Changes requested |
| Zhikang Dong (Dongzhikang) | [zero-coupon-bootstrapping](tasks/zero-coupon-bootstrapping.md) | Changes requested |
