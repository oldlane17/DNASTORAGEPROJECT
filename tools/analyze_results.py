#!/usr/bin/env python3
"""
Analyze volunteer-compute results for individual vs. together vs. hybrid encodings
against Chapter 8 theoretical benchmarks from Daniella Bar-Lev's lecture script:
  - Demand-weighted expected recovery time T_lambda = sum_i lambda_i E_i (Sec. 8.5.3)
  - Hyperbolic bound sum_i s_i / E_i <= 1 (Proposition 8.19 & Vlachos-Bar-Lev [VBL26])
  - File-dedicated MDS expectation (Proposition 8.18) & Systematic global MDS (eq. 8.26)

Usage:
  py tools/analyze_results.py --results-dir ../resultsDNASTORAGE/results
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dna_storage import (
    file_dedicated_mds_expectation,
    hamilton_apportion,
    hyperbolic_bound_lhs,
    systematic_global_mds_expectation,
    vbl_mixed_column_threshold,
)


def summarize_two_file(records: list[dict]) -> None:
    if not records:
        return
    print("\n=== two_file_encoding (Individual vs. Together vs. Hybrid) ===")
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        p = rec["params"]
        key = (int(p["s_hot"]), int(p["s_cold"]), int(p["n"]), float(p["p_hot"]))
        grouped[key].append(rec)

    for (s_hot, s_cold, n, p_hot), items in sorted(grouped.items()):
        k = s_hot + s_cold
        p_cold = 1.0 - p_hot
        # Theoretical systematic global MDS baseline (eq. 8.26)
        e_hot_mds = systematic_global_mds_expectation(n, k, s_hot)
        e_cold_mds = systematic_global_mds_expectation(n, k, s_cold)
        t_global_mds = p_hot * e_hot_mds + p_cold * e_cold_mds

        # Theoretical even file-dedicated MDS baseline (Prop. 8.18)
        alloc = hamilton_apportion(n - k, [1.0, 1.0])
        e_hot_fd = file_dedicated_mds_expectation(n, s_hot + alloc[0], s_hot)
        e_cold_fd = file_dedicated_mds_expectation(n, s_cold + alloc[1], s_cold)
        t_fd_mds = p_hot * e_hot_fd + p_cold * e_cold_fd

        print(
            f"\n(s_hot={s_hot}, s_cold={s_cold}, n={n}, p_hot={p_hot:.2f}) | "
            f"Theory T_lambda: GlobalMDS={t_global_mds:.3f}, EvenDedicatedMDS={t_fd_mds:.3f}, "
            f"VBL mixed<= {(k-2)/2:.1f}"
        )
        print(
            f"  {'mode':<12} {'n_hot':>5} {'shared':>6} {'E_hot':>8} {'E_cold':>8} "
            f"{'T_lambda':>9} {'sum(s/E)':>9}"
        )
        for rec in sorted(items, key=lambda r: r["result"]["t_lambda"]):
            p = rec["params"]
            r = rec["result"]
            hyp = hyperbolic_bound_lhs([s_hot, s_cold], [r["e_hot"], r["e_cold"]])
            print(
                f"  {r['encoding_mode']:<12} {int(p.get('n_hot', -1)):>5} "
                f"{int(p.get('shared_strands', 0)):>6} "
                f"{r['e_hot']:>8.3f} {r['e_cold']:>8.3f} {r['t_lambda']:>9.3f} {hyp:>9.4f}"
            )


def summarize_multi_file(records: list[dict], title: str) -> None:
    if not records:
        return
    print(f"\n=== {title} ===")
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        r = rec["result"]
        by_mode[r["encoding_mode"]].append(rec)

    print(f"  {'mode':<20} {'count':>5} {'mean T_lambda':>14} {'mean E_hot':>12} {'mean sum(s/E)':>14}")
    for mode, items in sorted(by_mode.items()):
        t_vals = [it["result"]["t_lambda"] for it in items]
        h_vals = [it["result"]["e_hottest"] for it in items]
        hyps = []
        for it in items:
            raw_sizes = it["params"].get("file_sizes", "")
            if raw_sizes:
                sizes = [int(x) for x in str(raw_sizes).replace(";", "|").split("|") if x.strip()]
                hyps.append(hyperbolic_bound_lhs(sizes, it["result"]["per_file_e"]))
        hyp_str = f"{sum(hyps)/len(hyps):.4f}" if hyps else "n/a"
        print(
            f"  {mode:<20} {len(items):>5} "
            f"{sum(t_vals)/len(t_vals):>14.3f} "
            f"{sum(h_vals)/len(h_vals):>12.3f} "
            f"{hyp_str:>14}"
        )


def summarize_error_rate_optimization(records: list[dict]) -> None:
    if not records:
        return
    print("\n=== error_rate_optimization (Detection, Correction & Idealized Rate = info_bits / sent_bits) ===")
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        r = rec["result"]
        key = (r["ins_rate"], r["del_rate"], r["sub_rate"])
        grouped[key].append(rec)

    for (ins_r, del_r, sub_r), items in sorted(grouped.items()):
        print(f"\nChannel (ins={ins_r:.3f}, del={del_r:.3f}, sub={sub_r:.3f}):")
        print(
            f"  {'mode':<16} {'info/sent':>10} {'rate':>7} {'detect':>8} {'correct':>8} "
            f"{'undetect':>9} {'goodput':>8}"
        )
        best = max(items, key=lambda it: it["result"]["effective_goodput_rate"])
        for rec in sorted(items, key=lambda it: (it["result"]["experiment_mode"], -it["result"]["nominal_rate"])):
            r = rec["result"]
            mark = " *" if rec is best else ""
            print(
                f"  {r['experiment_mode']:<16} {r['info_bits']:>4}/{r['sent_bits']:<5} "
                f"{r['nominal_rate']:>7.3f} {r['detection_rate']:>8.3f} {r['correction_rate']:>8.3f} "
                f"{r['undetected_error_rate']:>9.4f} {r['effective_goodput_rate']:>8.4f}{mark}"
            )
        br = best["result"]
        print(
            f"  -> Idealized rate for this channel: {br['experiment_mode']} at "
            f"R={br['nominal_rate']:.4f} ({br['info_bits']}/{br['sent_bits']} bits), "
            f"goodput={br['effective_goodput_rate']:.4f}, correction={br['correction_rate']:.3f}"
        )


def summarize_standardized_comparison(by_type: dict[str, list[dict]]) -> None:
    print("\n=== Standardized Cross-Job Comparison (Rate, Timing, Error Detection & Correction) ===")
    print(
        f"  {'job_type':<25} {'runs':>4} {'rate':>7} {'enc_ms':>8} {'dec_ms':>8} "
        f"{'detect':>7} {'correct':>8} {'goodput':>8}"
    )
    for jt, items in sorted(by_type.items()):
        valid = [it["result"] for it in items if "nominal_rate" in it.get("result", {})]
        if not valid:
            continue
        n = len(valid)
        print(
            f"  {jt:<25} {n:>4} "
            f"{sum(r['nominal_rate'] for r in valid)/n:>7.3f} "
            f"{sum(r['encode_time_ms'] for r in valid)/n:>8.2f} "
            f"{sum(r['decode_time_ms'] for r in valid)/n:>8.2f} "
            f"{sum(r['detection_rate'] for r in valid)/n:>7.3f} "
            f"{sum(r['correction_rate'] for r in valid)/n:>8.3f} "
            f"{sum(r['effective_goodput_rate'] for r in valid)/n:>8.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze accepted DNA storage compute results.")
    parser.add_argument("--results-dir", default="results", help="Path to results/<job_type>/<job_id>.json")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"No results directory found at {results_dir} (run once results are committed).")
        return 0

    by_type: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(results_dir.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        jt = data.get("job_type")
        if jt:
            by_type[jt].append(data)

    if not by_type:
        print(f"No result JSON files found under {results_dir}.")
        return 0

    print("Loaded accepted results:", {k: len(v) for k, v in sorted(by_type.items())})
    summarize_standardized_comparison(by_type)
    summarize_two_file(by_type.get("two_file_encoding", []))
    summarize_multi_file(by_type.get("multi_file_encoding", []), "multi_file_encoding")
    summarize_multi_file(by_type.get("size_asymmetry_sweep", []), "size_asymmetry_sweep")
    summarize_error_rate_optimization(by_type.get("error_rate_optimization", []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
