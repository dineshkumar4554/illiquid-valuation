# Benchmark report

Seeds: [7, 11, 13, 17, 19]; 3000 bonds x 360 days; fit on days < 240, evaluate on prints from day 240 on. Mean ± std over seeds.

## 1. Point accuracy (MAE vs hidden true price, price points per 100 face)

| method | MAE |
|---|---|
| carry_last_spread | 1.931 ± 0.182 |
| model_only | 2.015 ± 0.187 |
| fused (ours) | 1.251 ± 0.102 |

## 2. Interval calibration on held-out prints (coverage vs observed print; width in price points)

| nominal | method | coverage | width | interval score |
|---|---|---|---|---|
| 0.80 | gaussian_model_only | 0.783 ± 0.039 | 6.226 ± 1.105 | 9.376 ± 0.980 |
| 0.80 | gaussian_fused | 0.842 ± 0.007 | 4.408 ± 0.445 | 5.960 ± 0.496 |
| 0.80 | conformal_global | 0.804 ± 0.011 | 3.986 ± 0.325 | 5.937 ± 0.492 |
| 0.80 | conformal_mondrian | 0.802 ± 0.007 | 4.126 ± 0.303 | 5.802 ± 0.454 |
| 0.90 | gaussian_model_only | 0.881 ± 0.031 | 7.983 ± 1.415 | 11.481 ± 1.249 |
| 0.90 | gaussian_fused | 0.920 ± 0.004 | 5.654 ± 0.570 | 7.211 ± 0.588 |
| 0.90 | conformal_global | 0.904 ± 0.011 | 5.311 ± 0.456 | 7.205 ± 0.582 |
| 0.90 | conformal_mondrian | 0.901 ± 0.007 | 5.448 ± 0.443 | 6.955 ± 0.536 |
| 0.95 | gaussian_model_only | 0.931 ± 0.024 | 9.503 ± 1.681 | 13.802 ± 1.693 |
| 0.95 | gaussian_fused | 0.959 ± 0.002 | 6.733 ± 0.679 | 8.459 ± 0.709 |
| 0.95 | conformal_global | 0.955 ± 0.008 | 6.592 ± 0.598 | 8.478 ± 0.740 |
| 0.95 | conformal_mondrian | 0.954 ± 0.004 | 6.731 ± 0.487 | 8.072 ± 0.604 |

## 3. Calibration curve (mean abs gap, 20 nominal levels 0.05..0.99)

* Mondrian conformal ECE: 0.008 ± 0.006
* Model-only Gaussian ECE: 0.027 ± 0.016

Seed-7 curve (nominal -> empirical): 0.05->0.049, 0.10->0.093, 0.15->0.140, 0.20->0.186, 0.25->0.236, 0.30->0.283, 0.35->0.336, 0.40->0.386, 0.45->0.437, 0.49->0.485, 0.55->0.532, 0.59->0.582, 0.64->0.631, 0.69->0.683, 0.74->0.736, 0.79->0.781, 0.84->0.832, 0.89->0.880, 0.94->0.937, 0.99->0.989

## 4. Conditional coverage at nominal 90% (hits pooled over seeds; buckets with >= 100 events)

| bucket (pooled n) | gaussian_model_only | gaussian_fused | conformal_global | conformal_mondrian |
|---|---|---|---|---|
| rating IG(1-3) (7749) | 0.882 | 0.925 | 0.909 | 0.908 |
| rating mid(4-6) (18628) | 0.892 | 0.921 | 0.904 | 0.899 |
| rating HY(7-10) (11670) | 0.862 | 0.917 | 0.899 | 0.900 |
| no prior print (178) | 0.798 | 0.798 | 0.775 | 0.882 |
| stale<=10d (13275) | 0.893 | 0.960 | 0.950 | 0.902 |
| stale 10-60d (20198) | 0.883 | 0.909 | 0.887 | 0.901 |
| stale>60d (4396) | 0.835 | 0.860 | 0.841 | 0.899 |
| **worst abs gap** | 0.102 | 0.102 | 0.125 | 0.018 |

## 5. Liquidity-crisis stress (volatility x3, hidden illiquidity premium after day 240)

| nominal | static conformal | ACI (gamma=0.01) | ACI median q / static median q | ACI |gap| vs proven bound |
|---|---|---|---|---|
| 0.80 | 0.569 ± 0.023 | 0.800 ± 0.000 | 1.66x | 0.0003 <= 0.0106 |
| 0.90 | 0.693 ± 0.024 | 0.900 ± 0.000 | 1.70x | 0.0001 <= 0.0120 |
| 0.95 | 0.783 ± 0.024 | 0.950 ± 0.000 | 1.78x | 0.0001 <= 0.0126 |

Seed-7 90% coverage by 20-day block after the shock — static: 0.73, 0.66, 0.67, 0.69, 0.67, 0.63 | ACI: 0.90, 0.90, 0.90, 0.90, 0.90, 0.90

## 6. Throughput and latency

* Fit (ridge + scale model + shrinkage + conformal) on 3000 bonds x 240 days: **0.23 s**
* Batch valuation (100,000 requests, 3 interval levels): **430,998 valuations/s**
* Single-request latency: p50 1.54 ms, p95 1.70 ms, p99 3.08 ms
* Environment: Python 3.12.3, NumPy 2.5.4, 1 CPU(s), Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39
