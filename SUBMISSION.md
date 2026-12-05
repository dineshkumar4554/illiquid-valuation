# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** [COLLEGE NAME | ROLL NUMBER]
**GitHub Repository Link:** [REPO URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Rarely-traded bonds have no fresh price. Desks need (a) a point price and (b) an interval whose stated confidence is *true*, including for cold-start bonds, stale prints and liquidity crises. Wrong confidence mis-sizes risk.

## 2. Solution Approach with use-case
1. User supplies `(bond, as-of day)` and optionally the bond's last print `(day, price)`.
2. Engine returns a clean price plus 80/90/95% price intervals (any level on request).
3. Prints are fused with a market-anchored fundamental model; staleness automatically reduces trust.
4. ACI widens intervals online when the regime shifts.

**Trade-offs:** ridge + conformal over GP/deep models (closed-form, deterministic, defendable; lower accuracy ceiling). Symmetric log-spread intervals (positive spreads; asymmetric in price). Crisis needs ACI, paying ~1.7× wider intervals.

## 3. User Interface
CLI/library only: `python -m illiq.demo` → `results/report.md`; `IlliquidValuationEngine.value / value_one` API.

## 4. System Architecture & Technical Approach
Work in `z = log(spread-to-benchmark, bps)`.
* **Pricing:** closed-form geometric-series clean price (ACT/365F, stub-aware, accrued), bisection inversion; explicit cash-flow-grid oracle used in tests.
* **Fundamental model:** `z = m_t + w'(φ(x) − φ̄_t)`, ridge on a day-demeaned liquid panel; `m_t, φ̄_t` are same-day liquid-universe means (market anchor, also handles roll-down). Heteroskedastic scale σ(x) from log|residual| regression.
* **Stale-print fusion (OU/Kalman form):** `centre = model + σ·β₀e^(−d/θ)·clip(s_prev, ±4)`, `σ_f = σ·√vr(d)`. Fitted by least squares on historical print pairs. Winsorising bounds one print's influence.
* **Uncertainty:** Mondrian split-conformal on `|label − centre|/σ_f`, cells = history/staleness class × liquidity tercile × rating bucket (global fallback). Distribution-free and finite-sample valid; coverage transfers exactly to price via monotone `z→yield→price`.
* **Regime shift:** Adaptive Conformal Inference with rolling pool; miss rate within `(max(α,1−α)+γ)/(γT)` of target for *any* sequence.
* NumPy only; vectorised; engine has no randomness.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (40 tests, `make test`):** intervals nested across levels and contain the point; positive finite prices; bitwise determinism; batch ≡ single request; **no look-ahead** (destroying all post-split data leaves every fitted parameter and calibration score bit-identical); one print's influence ≤ β₀·σ·4; closed-form price = oracle (<1e-7); price↔yield round-trip <1e-9; finite-sample conformal coverage exact under exchangeability; ACI bound holds under abrupt/monotone drift.
**Edge cases:** corrupt prints (NaN, negative, 1e9, ∞) ignored not propagated; prints on/after as-of day ignored; cold-start bonds; matured bonds, out-of-window days and invalid reference data raise; zero-coupon, y=0, exact coupon multiples; random fuzz. Engine is stateless after `fit` (concurrent-read safe); ACI state is per-stream.

## 6. Empirical Benchmarks
Synthetic market with hidden truth: 3,000 bonds × 360 days, heavy-tailed (t₅) heteroskedastic shocks, a misspecified truth, liquid→illiquid covariate shift. Fit on days <240; test on ~7.6k later prints/seed; 5 seeds, mean ± std. Python 3.12.3, NumPy 2.5.4, 1 CPU.
* **MAE vs true price:** fused **1.25 ± 0.10**; carry-last-spread 1.93; model-only 2.02.
* **Coverage (80/90/95% nominal):** Mondrian conformal **0.802 / 0.901 / 0.954**; model-only Gaussian 0.783 / 0.881 / 0.931 (std up to 0.04).
* **Calibration error (ECE):** 0.008 vs Gaussian 0.027.
* **Worst conditional gap at 90% (pooled):** 0.018 vs 0.10–0.125 for baselines. Cold-start prints: 0.882 vs 0.775–0.80.
* **Crisis (vol ×3, hidden liquidity premium):** static coverage collapses to 0.693 (90% level); ACI holds **0.900** (|gap| 1e-4 ≤ bound 0.012).
* **Speed:** fit 0.23 s; **431k valuations/s** batch; single request p50 1.5 ms / p99 3.1 ms (closed-form pricer: 11× over grid version).
Caveat: synthetic data only; no real-market validation.

## 7. Trade-Off Analysis & Scalability Limits
Space vs speed: the liquid panel is materialised (T×N×d). At 10× (30k bonds, 10× history) it needs ~3 GB → replace with streaming sufficient statistics (XᵀX, Xᵀy), O(d²) memory. Hot-path bottleneck is the 42-iteration yield inversion of the last print per request → store `z_prev` at ingestion. Python GIL caps single-process scale → shard by bond over processes, or move kernels to Rust. Mondrian cells need ≥40 calibration points; at finer granularity use weighted conformal. ACI is sequential: one stream per shard.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic, via claude.ai) generated code, tests and drafts; I [REVIEW/EDIT THIS LINE TO REFLECT YOUR OWN USE].
1. **Subtle bug:** Mondrian fallback used the *global* quantile when a small cell couldn't resolve a level. A heavy-tailed cell then had q₀.₉₉ < q₀.₉₅, breaking interval nesting. Found by the nesting invariant test; fixed with `max(global, cell max)` and a regression test.
2. **Flawed assumption:** first fusion design was independent inverse-variance weighting. Both estimators contain the same residual `u_T`, so errors are correlated and intervals would be over-confident; replaced by the OU/Kalman shrinkage.
3. **Misleading metric:** a 36-event "no prior print" bucket showed 0.944 coverage per seed. Pooling across seeds and a minimum bucket size revealed the true figure (0.882).
