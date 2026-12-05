# Yubi Challenge – Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

An inference engine that prices non-actively-traded bonds and returns a **point price plus
price intervals whose stated confidence is empirically true** — including for bonds that have
never traded, bonds whose last print is months old, and during a liquidity crisis.

## Run it (one command)

```bash
make run          # docker build + run the full pipeline; report lands in ./results/
```

No Docker? `pip install -r requirements.txt && make local`. Tests: `make test` (40 tests, ~2 s).
The whole pipeline (5 seeds: data → fit → evaluate → crisis stress → throughput) takes ~15 s on one CPU,
well inside the 3-minute limit. Outputs: `results/report.md`, `results/benchmark.json`.

## Execution flow

```
 synthetic market (hidden truth)            ┌────────────────────────────────────────────┐
 ├─ liquid bonds: daily yield marks ───────▶│ 1. market anchor m_t, φ̄_t  (liquid means)  │
 └─ non-liquid bonds: sparse clean prints   │ 2. ridge  z = m_t + w'(φ − φ̄_t)             │  days < split
        │                                   │ 3. scale model σ(x)  (heteroskedastic)      │  ONLY
        │  print pairs (prev → next)        │ 4. OU shrinkage β0·e^(−d/θ), variance vr(d) │
        └──────────────────────────────────▶│ 5. Mondrian split-conformal on |err|/σ_f   │
                                            └───────────────┬────────────────────────────┘
 request (bond, day, [last print]) ─────────────────────────▼
   centre, σ_f  →  z ± q·σ_f  →  yield  →  clean price  (monotone map ⇒ coverage preserved)
   regime shift?  →  Adaptive Conformal Inference rescales q online (proven miss-rate bound)
```

## Layout

| path | purpose |
|---|---|
| `src/illiq/pricing.py` | closed-form clean price (ACT/365F, stub, accrued), bisection yield inversion, benchmark curve |
| `src/illiq/features.py` | frozen feature map for the fundamental model |
| `src/illiq/engine.py` | fit + `value()` / `value_one()` — model, fusion, conformal intervals |
| `src/illiq/conformal.py` | split/Mondrian conformal, Adaptive Conformal Inference |
| `src/illiq/synthetic.py` | market simulator with hidden truth, heavy tails, covariate + regime shift |
| `src/illiq/evaluation.py` | accuracy, calibration curve, conditional coverage, crisis stress, speed |
| `src/illiq/demo.py` | the one-command pipeline |
| `tests/` | pricing oracle parity, conformal guarantees, engine invariants, no-look-ahead, regime shift |
| `SUBMISSION.md` | the 800-word technical write-up |

## Using the engine

```python
from illiq.synthetic import generate_market
from illiq.engine import IlliquidValuationEngine

market, truth = generate_market(seed=7)
eng = IlliquidValuationEngine().fit(market)          # uses only data before market.split_day
eng.value_one(bond=1234, day=250, prev_day=231, prev_price=96.40, levels=(0.8, 0.9, 0.95))
# -> {'price': ..., 'yield': ..., 'spread_bps': ..., 'intervals': {0.9: (lo, hi), ...}, 'used_last_print': True, ...}
```
Omit `prev_day/prev_price` for a cold-start bond; the interval is then calibrated on cold-start history.

## Conventions & assumptions

* Prices are **clean** per 100 face; time is ACT/365F; compounding frequency = coupon frequency.
* Benchmark curve = fixed shape + daily parallel shift (provided to the engine, not estimated).
* Spreads are modelled in log-bps and floored at 1 bp; price map domain is 1 bp – 20,000 bp.
* Intervals are symmetric in log-spread (hence asymmetric in price).
* The labels used for calibration/coverage are **observed prints** (noisy, tick-rounded);
  coverage against the hidden true price is also reported and is within ~0.5 pt.

## Honest limitations

* Evaluated on a simulator I control (necessary to know the truth, but not real market data).
* Conformal validity assumes exchangeability within a Mondrian cell; under regime change use the ACI path
  (long-run, not per-day, guarantee) — it costs ~1.7× wider intervals in the stress test.
* Docker image was not built in the authoring sandbox (no network/Docker there); the pipeline and tests were
  run directly with the pinned Python 3.12.3 / NumPy 2.5.4.
