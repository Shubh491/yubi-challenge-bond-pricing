"""Deterministic benchmark suite comparing exact Decimal and vectorized float64 engines."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bondengine.fast import BatchGrid, price_batch, yield_batch  # noqa: E402
from bondengine.precision import decimal_context  # noqa: E402
from bondengine.pricing import build_grid, discounted_terms_from_grid, price_from_yield  # noqa: E402
from bondengine.schedule import BondTermSheet  # noqa: E402

_DAY_COUNTS = ("30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA")
_FREQUENCIES = (0, 1, 2, 4, 12)


def _generate_portfolio(
    n_bonds: int,
    n_scenarios: int,
    seed: int = 20261205,
) -> tuple[list[BondTermSheet], list[date], list[Decimal], np.ndarray]:
    rng = np.random.default_rng(seed)
    base_date = date(2018, 1, 1)

    bonds: list[BondTermSheet] = []
    settlements: list[date] = []
    yields_dec: list[Decimal] = []

    for i in range(n_bonds):
        issue_offset = int(rng.integers(0, 3650))
        term_days = int(rng.integers(90, 3650))
        issue = base_date + timedelta(days=issue_offset)
        maturity = issue + timedelta(days=term_days)
        settlement = issue + timedelta(days=int(rng.integers(0, term_days)))

        freq = int(_FREQUENCIES[int(rng.integers(0, len(_FREQUENCIES)))])
        dc_name = _DAY_COUNTS[int(rng.integers(0, len(_DAY_COUNTS)))]
        face = Decimal(str(int(rng.choice([100, 500, 1000, 5000]))))
        coupon_rate = Decimal("0") if freq == 0 else Decimal(f"{rng.uniform(0.01, 0.12):.4f}")
        y_dec = Decimal(f"{rng.uniform(-0.01, 0.40):.6f}")

        bonds.append(
            BondTermSheet(
                id=f"BENCH-{i:04d}",
                face_value=face,
                coupon_rate=coupon_rate,
                frequency=freq,
                issue_date=issue,
                maturity_date=maturity,
                day_count=dc_name,
            )
        )
        settlements.append(settlement)
        yields_dec.append(y_dec)

    base_y = np.array([float(y) for y in yields_dec], dtype=np.float64)
    shifts = rng.uniform(-0.01, 0.01, size=(n_scenarios, n_bonds))
    scenarios = np.maximum(base_y[None, :] + shifts, -0.5)
    # Keep scenario yields strictly within each bond's domain (-f_eff).
    f_eff = np.array([1.0 if b.frequency == 0 else float(b.frequency) for b in bonds], dtype=np.float64)
    scenarios = np.maximum(scenarios, -0.9 * f_eff[None, :])

    return bonds, settlements, yields_dec, scenarios


def run_benchmark(quick: bool = False, output_path: Path | None = None) -> dict[str, Any]:
    n_bonds = 300 if quick else 2000
    n_scenarios = 50 if quick else 200
    sample_size = min(300, n_bonds)
    n_reps = 5

    bonds, settlements, yields_dec, scenario_yields = _generate_portfolio(
        n_bonds=n_bonds,
        n_scenarios=n_scenarios,
        seed=20261205,
    )
    base_yields_f64 = np.array([float(y) for y in yields_dec], dtype=np.float64)

    # (a) Preparation: build CashFlowGrids (exact Decimal) + BatchGrid (float64)
    t0 = time.perf_counter()
    grids = [build_grid(b, s) for b, s in zip(bonds, settlements)]
    t_grids = time.perf_counter() - t0

    t1 = time.perf_counter()
    batch = BatchGrid.from_grids(grids)
    t_batch_pack = time.perf_counter() - t1
    prep_total_s = t_grids + t_batch_pack

    # (b) Exact engine latency on 300-bond sample
    sample_bonds = bonds[:sample_size]
    sample_settlements = settlements[:sample_size]
    sample_yields_dec = yields_dec[:sample_size]
    sample_yields_f64 = base_yields_f64[:sample_size]
    sample_batch = BatchGrid.from_grids(grids[:sample_size])

    exact_latencies_us: list[float] = []
    exact_results = []
    t_exact_start = time.perf_counter()
    for b, s, y_dec in zip(sample_bonds, sample_settlements, sample_yields_dec):
        ts = time.perf_counter()
        res = price_from_yield(b, s, y_dec)
        exact_latencies_us.append((time.perf_counter() - ts) * 1e6)
        exact_results.append(res)
    exact_total_s = time.perf_counter() - t_exact_start

    exact_lat_arr = np.array(exact_latencies_us, dtype=np.float64)
    exact_p50_us = float(np.percentile(exact_lat_arr, 50))
    exact_p95_us = float(np.percentile(exact_lat_arr, 95))
    exact_p99_us = float(np.percentile(exact_lat_arr, 99))
    exact_pricings_per_sec = sample_size / exact_total_s

    # (b2) Baseline (i): Exact Decimal repricing with prebuilt CashFlowGrids reused
    sample_grids = grids[:sample_size]
    prebuilt_latencies_us: list[float] = []
    t_prebuilt_start = time.perf_counter()
    with decimal_context():
        for g, y_dec in zip(sample_grids, sample_yields_dec):
            ts = time.perf_counter()
            terms = discounted_terms_from_grid(g, y_dec)
            _ = sum((pv for _, _, pv in terms), Decimal("0")) - g.accrued
            prebuilt_latencies_us.append((time.perf_counter() - ts) * 1e6)
    prebuilt_total_s = time.perf_counter() - t_prebuilt_start
    prebuilt_lat_arr = np.array(prebuilt_latencies_us, dtype=np.float64)
    prebuilt_p50_us = float(np.percentile(prebuilt_lat_arr, 50))
    prebuilt_p95_us = float(np.percentile(prebuilt_lat_arr, 95))
    prebuilt_p99_us = float(np.percentile(prebuilt_lat_arr, 99))
    prebuilt_pricings_per_sec = sample_size / prebuilt_total_s

    # (c) Fast path on same 300-bond sample + full N x S scenario grid
    _ = price_batch(sample_batch, sample_yields_f64)  # warmup
    sample_fast_times: list[float] = []
    sample_fast_out = None
    for _ in range(n_reps):
        ts = time.perf_counter()
        sample_fast_out = price_batch(sample_batch, sample_yields_f64)
        sample_fast_times.append(time.perf_counter() - ts)
    sample_fast_median_s = float(np.median(sample_fast_times))
    same_workload_speedup = exact_total_s / sample_fast_median_s

    # Full N x S scenarios (warmup + median of 5)
    for s_idx in range(min(2, n_scenarios)):
        _ = price_batch(batch, scenario_yields[s_idx])

    scenario_times: list[float] = []
    for _ in range(n_reps):
        ts = time.perf_counter()
        for s_idx in range(n_scenarios):
            _ = price_batch(batch, scenario_yields[s_idx])
        scenario_times.append(time.perf_counter() - ts)
    fast_scenario_median_s = float(np.median(scenario_times))
    total_fast_pricings = n_bonds * n_scenarios
    fast_pricings_per_sec = total_fast_pricings / fast_scenario_median_s
    fast_per_pricing_us = (fast_scenario_median_s / total_fast_pricings) * 1e6
    throughput_speedup = fast_pricings_per_sec / exact_pricings_per_sec
    fast_speedup_vs_prebuilt_grid = prebuilt_total_s / sample_fast_median_s

    # (c2) Baseline (ii): Fast path END-TO-END for one scenario (including grid preparation)
    _ = price_batch(batch, base_yields_f64)  # warmup
    one_scen_times: list[float] = []
    for _ in range(n_reps):
        ts = time.perf_counter()
        _ = price_batch(batch, base_yields_f64)
        one_scen_times.append(time.perf_counter() - ts)
    one_scen_median_s = float(np.median(one_scen_times))
    e2e_one_scenario_s = prep_total_s + one_scen_median_s
    e2e_pricings_per_sec = n_bonds / e2e_one_scenario_s
    e2e_per_pricing_us = (e2e_one_scenario_s / n_bonds) * 1e6
    e2e_speedup_vs_exact = e2e_pricings_per_sec / exact_pricings_per_sec

    # (d) yield_batch on full N bonds
    clean_100, _, _ = price_batch(batch, base_yields_f64)
    _ = yield_batch(batch, clean_100)  # warmup
    yield_times: list[float] = []
    n_fallback = 0
    for _ in range(n_reps):
        ts = time.perf_counter()
        _, _, n_fallback = yield_batch(batch, clean_100)
        yield_times.append(time.perf_counter() - ts)
    yield_median_s = float(np.median(yield_times))
    yield_solves_per_sec = n_bonds / yield_median_s

    # (e) Parity check on 300-bond sample
    assert sample_fast_out is not None
    f_clean, f_dirty, f_accrued = sample_fast_out
    d_clean = np.array([float(r.clean_per_100) for r in exact_results], dtype=np.float64)
    d_dirty = np.array([float(r.dirty_per_100) for r in exact_results], dtype=np.float64)
    d_accrued = np.array([float(r.accrued_per_100) for r in exact_results], dtype=np.float64)

    max_abs_clean_diff = float(np.max(np.abs(f_clean - d_clean)))
    max_abs_dirty_diff = float(np.max(np.abs(f_dirty - d_dirty)))
    max_abs_accrued_diff = float(np.max(np.abs(f_accrued - d_accrued)))
    max_abs_diff = max(max_abs_clean_diff, max_abs_dirty_diff, max_abs_accrued_diff)

    results: dict[str, Any] = {
        "mode": "quick" if quick else "full",
        "config": {
            "n_bonds": n_bonds,
            "n_scenarios": n_scenarios,
            "sample_size": sample_size,
            "repetitions": n_reps,
            "seed": 20261205,
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "preparation": {
            "build_grids_seconds": t_grids,
            "pack_batch_seconds": t_batch_pack,
            "total_seconds": prep_total_s,
        },
        "exact_engine": {
            "sample_size": sample_size,
            "total_seconds": exact_total_s,
            "pricings_per_second": exact_pricings_per_sec,
            "p50_us": exact_p50_us,
            "p95_us": exact_p95_us,
            "p99_us": exact_p99_us,
        },
        "exact_prebuilt_grid": {
            "sample_size": sample_size,
            "total_seconds": prebuilt_total_s,
            "pricings_per_second": prebuilt_pricings_per_sec,
            "p50_us": prebuilt_p50_us,
            "p95_us": prebuilt_p95_us,
            "p99_us": prebuilt_p99_us,
            "fast_speedup_vs_prebuilt_grid": fast_speedup_vs_prebuilt_grid,
        },
        "fast_path": {
            "same_sample_median_seconds": sample_fast_median_s,
            "same_sample_speedup": same_workload_speedup,
            "total_pricings": total_fast_pricings,
            "scenario_median_seconds": fast_scenario_median_s,
            "pricings_per_second": fast_pricings_per_sec,
            "per_pricing_us": fast_per_pricing_us,
            "throughput_speedup": throughput_speedup,
        },
        "fast_path_end_to_end_1_scenario": {
            "n_bonds": n_bonds,
            "prep_seconds": prep_total_s,
            "price_batch_median_seconds": one_scen_median_s,
            "total_seconds": e2e_one_scenario_s,
            "pricings_per_second": e2e_pricings_per_sec,
            "per_pricing_us": e2e_per_pricing_us,
            "speedup_vs_exact": e2e_speedup_vs_exact,
        },
        "yield_batch": {
            "n_bonds": n_bonds,
            "median_seconds": yield_median_s,
            "solves_per_second": yield_solves_per_sec,
            "n_fallback": n_fallback,
        },
        "parity_sample_300": {
            "max_abs_clean_per_100_diff": max_abs_clean_diff,
            "max_abs_dirty_per_100_diff": max_abs_dirty_diff,
            "max_abs_accrued_per_100_diff": max_abs_accrued_diff,
            "max_abs_diff": max_abs_diff,
        },
    }

    out_file = output_path if output_path is not None else REPO_ROOT / "benchmarks" / "results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(results, indent=2) + "\n")

    _print_summary(results, out_file)
    return results


def _print_summary(results: dict[str, Any], out_file: Path) -> None:
    env = results["environment"]
    cfg = results["config"]
    prep = results["preparation"]
    ex = results["exact_engine"]
    epg = results["exact_prebuilt_grid"]
    fp = results["fast_path"]
    e2e = results["fast_path_end_to_end_1_scenario"]
    yb = results["yield_batch"]
    par = results["parity_sample_300"]

    print(
        f"Environment: Python {env['python_version']} | NumPy {env['numpy_version']} | "
        f"{env['platform']} | CPUs: {env['cpu_count']}"
    )
    print(f"Benchmark mode: {results['mode']} (N={cfg['n_bonds']}, S={cfg['n_scenarios']})")
    print(
        f"  (a) Preparation ({cfg['n_bonds']} grids + BatchGrid): "
        f"{prep['total_seconds']:.4f} s "
        f"(grids={prep['build_grids_seconds']:.4f} s, pack={prep['pack_batch_seconds']:.4f} s)"
    )
    print(
        f"  (b) Exact Decimal ({ex['sample_size']} bonds): "
        f"{ex['total_seconds']:.4f} s | {ex['pricings_per_second']:.1f} pricings/s | "
        f"p50={ex['p50_us']:.1f} us, p95={ex['p95_us']:.1f} us, p99={ex['p99_us']:.1f} us"
    )
    print(
        f"  (b2) Exact Decimal prebuilt-grid ({epg['sample_size']} bonds): "
        f"{epg['total_seconds']:.4f} s | {epg['pricings_per_second']:.1f} pricings/s | "
        f"p50={epg['p50_us']:.1f} us, p95={epg['p95_us']:.1f} us, p99={epg['p99_us']:.1f} us | "
        f"fast speedup={epg['fast_speedup_vs_prebuilt_grid']:.1f}x"
    )
    print(
        f"  (c) Fast path ({fp['total_pricings']} pricings, median of {cfg['repetitions']}): "
        f"{fp['scenario_median_seconds']:.5f} s | {fp['pricings_per_second']:,.0f} pricings/s | "
        f"{fp['per_pricing_us']:.3f} us/pricing | "
        f"speedup={fp['same_sample_speedup']:.1f}x (same 300-bond sample), "
        f"{fp['throughput_speedup']:.1f}x (throughput)"
    )
    print(
        f"  (c2) Fast path end-to-end 1 scenario ({e2e['n_bonds']} bonds, incl. grid prep): "
        f"{e2e['total_seconds']:.4f} s | {e2e['pricings_per_second']:,.0f} pricings/s | "
        f"{e2e['per_pricing_us']:.2f} us/pricing | speedup={e2e['speedup_vs_exact']:.1f}x vs exact"
    )
    print(
        f"  (d) yield_batch ({yb['n_bonds']} bonds, median of {cfg['repetitions']}): "
        f"{yb['median_seconds']:.5f} s | {yb['solves_per_second']:,.0f} solves/s | "
        f"fallback={yb['n_fallback']}"
    )
    print(
        f"  (e) Parity ({ex['sample_size']}-bond sample): "
        f"max |float64 - Decimal| per 100 = {par['max_abs_diff']:.3e}"
    )
    print(f"Saved benchmark results to {out_file}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Bond Pricing Engine benchmark.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmark (N=300, S=50) instead of full (N=2000, S=200).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: benchmarks/results.json).",
    )
    args = parser.parse_args(argv)
    run_benchmark(quick=args.quick, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
