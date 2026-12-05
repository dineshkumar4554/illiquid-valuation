"""One-command end-to-end demo: generate data -> fit -> evaluate -> benchmark -> report.

    python -m illiq.demo            # 5 seeds, ~1 minute on one CPU
    python -m illiq.demo --seeds 2  # quick
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import evaluation as E
from .engine import IlliquidValuationEngine
from .synthetic import generate_market

SEEDS = (7, 11, 13, 17, 19)
METHODS = ("gaussian_model_only", "gaussian_fused", "conformal_global", "conformal_mondrian")


def _ms(xs) -> str:
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f} ± {xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def run(n_seeds: int, out_dir: str) -> dict:
    t_start = time.time()
    seeds = SEEDS[:n_seeds]
    calm, crisis, perf = [], [], None
    for sd in seeds:
        mk, tr = generate_market(seed=sd, regime="calm")
        t0 = time.perf_counter()
        eng = IlliquidValuationEngine().fit(mk)
        fit_s = time.perf_counter() - t0
        calm.append(E.evaluate_calm(eng, mk, tr))
        if perf is None:
            perf = E.benchmark_performance(eng, mk)
            perf["fit_seconds"] = fit_s
            perf["n_bonds"], perf["n_days"] = len(mk.table), mk.n_days
        mkc, _ = generate_market(seed=sd, regime="crisis")
        crisis.append(E.evaluate_regime_shift(IlliquidValuationEngine().fit(mkc), mkc))
        print(f"  seed {sd}: done ({time.time() - t_start:.0f}s elapsed)", flush=True)

    lines = ["# Benchmark report", "",
             f"Seeds: {list(seeds)}; {perf['n_bonds']} bonds x {perf['n_days']} days; fit on days < 240, "
             "evaluate on prints from day 240 on. Mean ± std over seeds.", ""]

    lines += ["## 1. Point accuracy (MAE vs hidden true price, price points per 100 face)", "",
              "| method | MAE |", "|---|---|"]
    for k in calm[0]["mae_vs_true_price"]:
        lines.append(f"| {k} | {_ms([c['mae_vs_true_price'][k] for c in calm])} |")

    lines += ["", "## 2. Interval calibration on held-out prints (coverage vs observed print; width in price points)", "",
              "| nominal | method | coverage | width | interval score |", "|---|---|---|---|---|"]
    for L in E.LEVELS:
        for m in METHODS:
            cs = [c["intervals"][str(L)][m] for c in calm]
            lines.append(f"| {L:.2f} | {m} | {_ms([c['coverage_vs_print'] for c in cs])} | "
                         f"{_ms([c['mean_width'] for c in cs])} | {_ms([c['interval_score'] for c in cs])} |")

    lines += ["", "## 3. Calibration curve (mean abs gap, 20 nominal levels 0.05..0.99)", "",
              f"* Mondrian conformal ECE: {_ms([c['calibration_curve']['ece_conformal'] for c in calm])}",
              f"* Model-only Gaussian ECE: {_ms([c['calibration_curve']['ece_gaussian'] for c in calm])}", ""]
    cc = calm[0]["calibration_curve"]
    lines += ["Seed-%d curve (nominal -> empirical): " % seeds[0]
              + ", ".join(f"{l:.2f}->{v:.3f}" for l, v in zip(cc["levels"], cc["conformal_mondrian"])), ""]

    lines += [f"## 4. Conditional coverage at nominal 90% (hits pooled over seeds; buckets with >= {E.MIN_BUCKET} events)", "",
              "| bucket (pooled n) | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    gaps = {m: [] for m in METHODS}
    for b in calm[0]["conditional_hits_n_90"][METHODS[0]]:
        n_tot = sum(c["conditional_hits_n_90"][METHODS[0]][b][1] for c in calm)
        row = []
        for m in METHODS:
            h = sum(c["conditional_hits_n_90"][m][b][0] for c in calm)
            if n_tot >= E.MIN_BUCKET:
                row.append(f"{h / n_tot:.3f}")
                gaps[m].append(abs(h / n_tot - 0.9))
            else:
                row.append("n/a")
        lines.append(f"| {b} ({n_tot}) | " + " | ".join(row) + " |")
    lines.append("| **worst abs gap** | " + " | ".join(f"{max(gaps[m]):.3f}" for m in METHODS) + " |")

    lines += ["", "## 5. Liquidity-crisis stress (volatility x3, hidden illiquidity premium after day 240)", "",
              "| nominal | static conformal | ACI (gamma=0.01) | ACI median q / static median q | ACI |gap| vs proven bound |",
              "|---|---|---|---|---|"]
    for L in E.LEVELS:
        v = [c["levels"][str(L)] for c in crisis]
        ratio = np.mean([x["median_q_aci"] / x["median_q_static"] for x in v])
        lines.append(f"| {L:.2f} | {_ms([x['coverage_static'] for x in v])} | {_ms([x['coverage_aci'] for x in v])} | "
                     f"{ratio:.2f}x | {np.mean([x['aci_abs_gap'] for x in v]):.4f} <= {np.mean([x['aci_bound'] for x in v]):.4f} |")
    v0 = crisis[0]["levels"]["0.9"]
    lines += ["", f"Seed-{seeds[0]} 90% coverage by 20-day block after the shock — static: "
              + ", ".join(f"{x:.2f}" for x in v0["coverage_by_20d_block_static"]) + " | ACI: "
              + ", ".join(f"{x:.2f}" for x in v0["coverage_by_20d_block_aci"]), ""]

    lines += ["## 6. Throughput and latency", "",
              f"* Fit (ridge + scale model + shrinkage + conformal) on {perf['n_bonds']} bonds x 240 days: **{perf['fit_seconds']:.2f} s**",
              f"* Batch valuation ({perf['batch_size']:,} requests, 3 interval levels): **{perf['batch_valuations_per_sec']:,.0f} valuations/s**",
              f"* Single-request latency: p50 {perf['single_latency_ms']['p50']:.2f} ms, p95 {perf['single_latency_ms']['p95']:.2f} ms, "
              f"p99 {perf['single_latency_ms']['p99']:.2f} ms",
              f"* Environment: Python {perf['environment']['python']}, NumPy {perf['environment']['numpy']}, "
              f"{perf['environment']['cpus']} CPU(s), {perf['environment']['platform']}", ""]

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out_dir, "benchmark.json"), "w") as f:
        json.dump({"seeds": list(seeds), "calm": calm, "crisis": crisis, "performance": perf}, f, indent=1)
    print("\n".join(lines))
    print(f"\nWrote {out_dir}/report.md and benchmark.json  (total {time.time() - t_start:.0f}s)")
    return {"calm": calm, "crisis": crisis, "performance": perf}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5, choices=range(1, 6))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.seeds, a.out)


if __name__ == "__main__":
    main()
