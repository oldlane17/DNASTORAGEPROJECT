#!/usr/bin/env python3
"""
Plot volunteer-compute results across all DNA storage experiments.

Loads completed result JSONs from the sibling results repository
(default: <repo_parent>/resultsDNASTORAGE/results, resolved relative to __file__)
and generates PNG plots in `plots/`.

Usage:
  py tools/plot_results.py
  py tools/plot_results.py --results-dir ../resultsDNASTORAGE/results --out-dir plots
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_local_results(results_dir: Path) -> dict[str, list[dict]]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(results_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "job_type" in data and "result" in data:
            by_type[data["job_type"]].append(data)
    return by_type


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")


def plot_two_file(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    modes = sorted(by_mode.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. T_lambda, E_hot, E_cold by mode
    x = np.arange(len(modes))
    w = 0.25
    t_means = [np.mean([r["result"]["t_lambda"] for r in by_mode[m]]) for m in modes]
    h_means = [np.mean([r["result"]["e_hot"] for r in by_mode[m]]) for m in modes]
    c_means = [np.mean([r["result"]["e_cold"] for r in by_mode[m]]) for m in modes]
    axes[0].bar(x - w, t_means, w, label="T_lambda")
    axes[0].bar(x, h_means, w, label="E_hot")
    axes[0].bar(x + w, c_means, w, label="E_cold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modes, rotation=20, ha="right")
    axes[0].set_ylabel("Expected draws")
    axes[0].set_title("Two-File: Recovery Draws by Mode")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 2. T_lambda vs p_hot
    for m in modes:
        pts = sorted((float(r["params"].get("p_hot", 0)), r["result"]["t_lambda"]) for r in by_mode[m])
        by_p: dict[float, list[float]] = defaultdict(list)
        for p, v in pts:
            by_p[p].append(v)
        xs = sorted(by_p.keys())
        ys = [np.mean(by_p[p]) for p in xs]
        axes[1].plot(xs, ys, marker="o", label=m)
    axes[1].set_xlabel("p_hot (hot file demand)")
    axes[1].set_ylabel("Mean T_lambda")
    axes[1].set_title("Two-File: T_lambda vs Hot Demand")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # 3. Encode + Decode time by mode
    enc_ms = [np.mean([r["result"].get("encode_time_ms", 0.0) for r in by_mode[m]]) for m in modes]
    dec_ms = [np.mean([r["result"].get("decode_time_ms", 0.0) for r in by_mode[m]]) for m in modes]
    axes[2].bar(x, enc_ms, label="encode_time_ms")
    axes[2].bar(x, dec_ms, bottom=enc_ms, label="decode_time_ms")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(modes, rotation=20, ha="right")
    axes[2].set_ylabel("Time (ms)")
    axes[2].set_title("Two-File: Encode & Decode Speed")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    _save_fig(fig, out_dir, "01_two_file_encoding.png")


def plot_multi_file(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    modes = sorted(by_mode.keys())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Normalized T_lambda / f vs f (log x)
    for m in modes:
        by_f: dict[int, list[float]] = defaultdict(list)
        for rec in by_mode[m]:
            f_val = int(rec["result"]["f"])
            by_f[f_val].append(rec["result"]["t_lambda"] / max(1, f_val))
        xs = sorted(by_f.keys())
        ys = [np.mean(by_f[fv]) for fv in xs]
        axes[0].plot(xs, ys, marker="o", label=m)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Number of files f (log scale)")
    axes[0].set_ylabel("T_lambda / f (draws per file)")
    axes[0].set_title("Multi-File: Normalized Recovery vs File Count")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    # 2. Mean T_lambda, E_hottest, E_coldest by mode
    x = np.arange(len(modes))
    t_vals = [np.mean([r["result"]["t_lambda"] for r in by_mode[m]]) for m in modes]
    h_vals = [np.mean([r["result"]["e_hottest"] for r in by_mode[m]]) for m in modes]
    axes[1].bar(x - 0.18, t_vals, 0.36, label="Mean T_lambda")
    axes[1].bar(x + 0.18, h_vals, 0.36, label="Mean E_hottest")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(modes, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Expected draws")
    axes[1].set_title("Multi-File: Strategy Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    # 3. Runtime (encode + decode) vs f
    by_f_time: dict[int, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for rec in records:
        f_val = int(rec["result"]["f"])
        by_f_time[f_val][0].append(rec["result"].get("encode_time_ms", 0.0))
        by_f_time[f_val][1].append(rec["result"].get("decode_time_ms", 0.0))
    fs = sorted(by_f_time.keys())
    enc_means = [max(1e-3, float(np.mean(by_f_time[fv][0]))) for fv in fs]
    dec_means = [max(1e-3, float(np.mean(by_f_time[fv][1]))) for fv in fs]
    axes[2].plot(fs, enc_means, marker="s", label="encode_time_ms")
    axes[2].plot(fs, dec_means, marker="o", label="decode_time_ms")
    axes[2].axvline(1000, color="gray", linestyle="--", linewidth=1, label="f=1000 solver switch")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Number of files f (log scale)")
    axes[2].set_ylabel("Time (ms, log scale)")
    axes[2].set_title("Multi-File: Encode / Decode Scaling")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    _save_fig(fig, out_dir, "02_multi_file_scaling.png")


def plot_size_asymmetry(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in sorted(by_mode.keys()):
        by_r: dict[float, list[float]] = defaultdict(list)
        by_f: dict[int, list[float]] = defaultdict(list)
        for rec in by_mode[m]:
            r = rec["result"]
            by_r[round(float(r.get("size_ratio", 1.0)), 2)].append(r["t_lambda"])
            by_f[int(r["f"])].append(r["t_lambda"] / max(1, int(r["f"])))
        rs = sorted(by_r.keys())
        axes[0].plot(rs, [np.mean(by_r[rv]) for rv in rs], marker="o", label=m)
        fs = sorted(by_f.keys())
        axes[1].plot(fs, [np.mean(by_f[fv]) for fv in fs], marker="o", label=m)

    axes[0].set_xlabel("File size ratio (max / min)")
    axes[0].set_ylabel("Mean T_lambda")
    axes[0].set_title("Size Asymmetry: T_lambda vs Size Ratio")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of files f (log scale)")
    axes[1].set_ylabel("T_lambda / f")
    axes[1].set_title("Size Asymmetry: Scaling Across File Counts")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)

    _save_fig(fig, out_dir, "03_size_asymmetry_sweep.png")


def plot_indel_stability(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    modes = sorted(by_mode.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    x = np.arange(len(modes))
    hot_s = [np.mean([r["result"]["hot_success_rate"] for r in by_mode[m]]) for m in modes]
    cold_s = [np.mean([r["result"]["cold_success_rate"] for r in by_mode[m]]) for m in modes]
    both_s = [np.mean([r["result"]["both_success_rate"] for r in by_mode[m]]) for m in modes]
    axes[0].bar(x - 0.25, hot_s, 0.25, label="hot_success")
    axes[0].bar(x, cold_s, 0.25, label="cold_success")
    axes[0].bar(x + 0.25, both_s, 0.25, label="both_success")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modes, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Success rate")
    axes[0].set_title("Indel Stability: Recovery Rates by Mode")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    for m in modes:
        by_drop: dict[float, list[float]] = defaultdict(list)
        by_loss: dict[int, list[float]] = defaultdict(list)
        for rec in by_mode[m]:
            r = rec["result"]
            by_drop[round(float(r["dropout_rate"]), 3)].append(r["t_lambda_cond"])
            by_loss[int(r["permanent_loss"])].append(r["both_success_rate"])
        ds = sorted(by_drop.keys())
        axes[1].plot(ds, [np.mean(by_drop[d]) for d in ds], marker="o", label=m)
        ls = sorted(by_loss.keys())
        axes[2].plot(ls, [np.mean(by_loss[l]) for l in ls], marker="s", label=m)

    axes[1].set_xlabel("Read dropout rate")
    axes[1].set_ylabel("Mean T_lambda_cond")
    axes[1].set_title("Indel Stability: Conditional Draws vs Dropout")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)

    axes[2].set_xlabel("Permanent strand loss count")
    axes[2].set_ylabel("Both-file success rate")
    axes[2].set_title("Indel Stability: Survival vs Permanent Loss")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3)

    _save_fig(fig, out_dir, "04_indel_channel_stability.png")


def plot_sitemap(reg_records: list[dict], cache_records: list[dict], out_dir: Path) -> None:
    if not reg_records and not cache_records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    if reg_records:
        by_var: dict[str, list[dict]] = defaultdict(list)
        for rec in reg_records:
            by_var[rec["result"].get("variant", "unknown")].append(rec)
        vars_ = sorted(by_var.keys())
        x = np.arange(len(vars_))
        reg_w = [np.mean([r["result"]["reg_weighted"] for r in by_var[v]]) for v in vars_]
        data_w = [np.mean([r["result"]["data_weighted"] for r in by_var[v]]) for v in vars_]
        axes[0].bar(x, reg_w, label="Registry (sitemap.xml)")
        axes[0].bar(x, data_w, bottom=reg_w, label="Data pool")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(vars_, rotation=15, ha="right")
        axes[0].set_ylabel("Weighted expected draws")
        axes[0].set_title("Sitemap Registry: Two-Stage Retrieval Breakdown")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.3)

    if cache_records:
        by_var_c: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
        for rec in cache_records:
            r = rec["result"]
            by_var_c[r.get("variant", "unknown")][round(float(r["cache_hit_prob"]), 2)].append(r["t_lambda"])
        for v in sorted(by_var_c.keys()):
            ps = sorted(by_var_c[v].keys())
            axes[1].plot(ps, [np.mean(by_var_c[v][p]) for p in ps], marker="o", label=v)
        axes[1].set_xlabel("Cache hit probability")
        axes[1].set_ylabel("Mean total T_lambda")
        axes[1].set_title("Sitemap Cache Hit: Total Retrieval vs Cache Hit Prob")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)

    _save_fig(fig, out_dir, "05_sitemap_registry_and_cache.png")


def plot_error_rate_opt(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    for m in sorted(by_mode.keys()):
        pts = sorted(
            (r["result"].get("nominal_rate", r["result"].get("code_rate", 0.0)),
             r["result"]["effective_goodput_rate"],
             r["result"]["detection_rate"],
             r["result"]["correction_rate"])
            for r in by_mode[m]
        )
        axes[0].scatter([p[0] for p in pts], [p[1] for p in pts], label=m, alpha=0.8)
        axes[1].scatter([p[0] for p in pts], [p[2] for p in pts], label=f"{m} detect", marker="^", alpha=0.7)
        axes[1].scatter([p[0] for p in pts], [p[3] for p in pts], label=f"{m} correct", marker="o", alpha=0.7)

    axes[0].set_xlabel("Nominal rate (info_bits / sent_bits)")
    axes[0].set_ylabel("Effective goodput rate")
    axes[0].set_title("Error-Rate Optimization: Goodput vs Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Nominal rate (info_bits / sent_bits)")
    axes[1].set_ylabel("Rate (0..1)")
    axes[1].set_title("Error-Rate Optimization: Detection & Correction")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)

    # Total error rate vs effective goodput
    tot_err = [r["result"]["ins_rate"] + r["result"]["del_rate"] + r["result"]["sub_rate"] for r in records]
    goodput = [r["result"]["effective_goodput_rate"] for r in records]
    axes[2].scatter(tot_err, goodput, c=[r["result"].get("nominal_rate", 0.5) for r in records], cmap="viridis")
    axes[2].set_xlabel("Total channel error rate (ins + del + sub)")
    axes[2].set_ylabel("Effective goodput rate")
    axes[2].set_title("Goodput vs Channel Error Rate (color = nominal rate)")
    axes[2].grid(alpha=0.3)

    _save_fig(fig, out_dir, "06_error_rate_optimization.png")


def plot_composite_and_cnn(comp_records: list[dict], cnn_records: list[dict], out_dir: Path) -> None:
    if not comp_records and not cnn_records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    if comp_records:
        by_mode: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for rec in comp_records:
            r = rec["result"]
            by_mode[r["alphabet_mode"]][int(r["read_depth"])].append(r["effective_bits_per_cycle"])
        for m in sorted(by_mode.keys()):
            ds = sorted(by_mode[m].keys())
            axes[0].plot(ds, [np.mean(by_mode[m][d]) for d in ds], marker="o", label=m)
        axes[0].set_xlabel("Read depth")
        axes[0].set_ylabel("Effective bits / cycle")
        axes[0].set_title("Composite DNA Alphabet: Density vs Read Depth")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

    if cnn_records:
        sub_rates = [r["result"]["sub_rate"] for r in cnn_records]
        psnr = [r["result"].get("psnr_db", r["result"].get("psnr", 0.0)) for r in cnn_records]
        axes[1].scatter(sub_rates, psnr, alpha=0.85)
        axes[1].set_xlabel("Substitution error rate")
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_title("CNN DNA Compression: Reconstruction Quality vs Error Rate")
        axes[1].grid(alpha=0.3)

    _save_fig(fig, out_dir, "07_composite_and_cnn.png")


def plot_cross_job_dashboard(by_type: dict[str, list[dict]], out_dir: Path) -> None:
    jtypes = sorted(by_type.keys())
    if not jtypes:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    counts = [len(by_type[jt]) for jt in jtypes]
    y = np.arange(len(jtypes))
    axes[0].barh(y, counts)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(jtypes, fontsize=8)
    axes[0].set_xlabel("Validated result count")
    axes[0].set_title("Completed Results per Job Type")
    axes[0].grid(axis="x", alpha=0.3)

    enc_means = [np.mean([r["result"].get("encode_time_ms", 0.0) for r in by_type[jt]]) for jt in jtypes]
    dec_means = [np.mean([r["result"].get("decode_time_ms", 0.0) for r in by_type[jt]]) for jt in jtypes]
    axes[1].barh(y - 0.18, enc_means, 0.36, label="encode_time_ms")
    axes[1].barh(y + 0.18, dec_means, 0.36, label="decode_time_ms")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(jtypes, fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Mean time (ms, log scale)")
    axes[1].set_title("Mean Encode & Decode Time by Job Type")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.3)

    _save_fig(fig, out_dir, "08_cross_job_dashboard.png")


def _paradigm_of(mode: str) -> str:
    m = mode.lower()
    if m == "together":
        return "together"
    if m in ("hybrid", "temperature_tiered", "systematic_repeat_hot", "pairwise_hot_cold", "vbl_boundary_hybrid"):
        return "hybrid"
    return "individual"


def plot_paradigm_comparison(by_type: dict[str, list[dict]], out_dir: Path) -> None:
    """Compare Individual vs Together vs Hybrid across recovery, latency, speed, and stability."""
    families = ["individual", "together", "hybrid"]
    mfe = by_type.get("multi_file_encoding", [])
    ics = by_type.get("indel_channel_stability", [])
    if not mfe and not ics:
        return

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    if mfe:
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for rec in mfe:
            by_fam[_paradigm_of(rec["result"].get("encoding_mode", ""))].append(rec)

        # 1. T_lambda / f vs f by family
        for fam in families:
            by_f: dict[int, list[float]] = defaultdict(list)
            for rec in by_fam[fam]:
                fv = int(rec["result"]["f"])
                by_f[fv].append(rec["result"]["t_lambda"] / max(1, fv))
            fs = sorted(by_f.keys())
            if fs:
                axes[0].plot(fs, [np.mean(by_f[fv]) for fv in fs], marker="o", label=fam)
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Number of files f (log scale)")
        axes[0].set_ylabel("T_lambda / f (draws per file)")
        axes[0].set_title("Recovery Cost: Individual vs Together vs Hybrid")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # 2. Hottest vs Coldest file latency (normalized by f)
        x = np.arange(len(families))
        hot_norm = [np.mean([r["result"]["e_hottest"] / max(1, r["result"]["f"]) for r in by_fam[fam]]) if by_fam[fam] else 0.0 for fam in families]
        cold_norm = [np.mean([r["result"]["e_coldest"] / max(1, r["result"]["f"]) for r in by_fam[fam]]) if by_fam[fam] else 0.0 for fam in families]
        axes[1].bar(x - 0.18, hot_norm, 0.36, label="e_hottest / f")
        axes[1].bar(x + 0.18, cold_norm, 0.36, label="e_coldest / f")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(families)
        axes[1].set_ylabel("Normalized draws / f")
        axes[1].set_title("Hot vs Cold File Latency")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)

        # 3. Mean encode + decode time
        enc_t = [np.mean([r["result"].get("encode_time_ms", 0.0) for r in by_fam[fam]]) if by_fam[fam] else 0.0 for fam in families]
        dec_t = [np.mean([r["result"].get("decode_time_ms", 0.0) for r in by_fam[fam]]) if by_fam[fam] else 0.0 for fam in families]
        axes[2].bar(x, enc_t, label="encode_time_ms")
        axes[2].bar(x, dec_t, bottom=enc_t, label="decode_time_ms")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(families)
        axes[2].set_ylabel("Mean time (ms)")
        axes[2].set_title("Encode & Decode Speed by Paradigm")
        axes[2].legend()
        axes[2].grid(axis="y", alpha=0.3)

    if ics:
        by_fam_i: dict[str, list[dict]] = defaultdict(list)
        for rec in ics:
            by_fam_i[_paradigm_of(rec["result"].get("encoding_mode", ""))].append(rec)
        x = np.arange(len(families))
        both_s = [np.mean([r["result"]["both_success_rate"] for r in by_fam_i[fam]]) if by_fam_i[fam] else 0.0 for fam in families]
        goodput = [np.mean([r["result"]["effective_goodput_rate"] for r in by_fam_i[fam]]) if by_fam_i[fam] else 0.0 for fam in families]
        axes[3].bar(x - 0.18, both_s, 0.36, label="both_success_rate")
        axes[3].bar(x + 0.18, goodput, 0.36, label="effective_goodput")
        axes[3].set_xticks(x)
        axes[3].set_xticklabels(families)
        axes[3].set_ylim(0, 1.05)
        axes[3].set_ylabel("Rate (0..1)")
        axes[3].set_title("Indel Stability & Goodput by Paradigm")
        axes[3].legend()
        axes[3].grid(axis="y", alpha=0.3)

    _save_fig(fig, out_dir, "09_individual_vs_together_vs_hybrid.png")


def plot_web_cascade(records: list[dict], out_dir: Path) -> None:
    if not records:
        return
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_mode[rec["result"].get("encoding_mode", "unknown")].append(rec)

    modes = sorted(by_mode.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    x = np.arange(len(modes))
    buf_m = [np.mean([r["result"]["t_lambda"] for r in by_mode[m]]) for m in modes]
    wav_m = [np.mean([r["result"]["t_lambda_wavefront"] for r in by_mode[m]]) for m in modes]
    axes[0].bar(x - 0.18, buf_m, 0.36, label="Buffered closure (t_lambda)")
    axes[0].bar(x + 0.18, wav_m, 0.36, label="Sequential wavefront")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modes, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Weighted expected draws")
    axes[0].set_title("Web Cascade: Buffered vs Wavefront Draws")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    for m in modes:
        by_f: dict[int, list[float]] = defaultdict(list)
        for rec in by_mode[m]:
            fv = int(rec["result"]["f"])
            by_f[fv].append(rec["result"]["t_lambda"] / max(1, fv))
        fs = sorted(by_f.keys())
        axes[1].plot(fs, [np.mean(by_f[fv]) for fv in fs], marker="o", label=m)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total asset count f (log scale)")
    axes[1].set_ylabel("t_lambda / f")
    axes[1].set_title("Web Cascade: Scaling Across DAG Sizes")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    _save_fig(fig, out_dir, "10_web_cascade_retrieval.png")


def main() -> int:
    default_results_dir = Path(__file__).resolve().parent.parent.parent / "resultsDNASTORAGE" / "results"
    parser = argparse.ArgumentParser(description="Plot DNA storage volunteer-compute results")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir,
        help="Local directory containing per-job-type result folders",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("plots"), help="Output directory for PNG plots")
    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"Results directory not found: {args.results_dir}")
        return 1

    by_type = _load_local_results(args.results_dir)

    total = sum(len(v) for v in by_type.values())
    if total == 0:
        print("No result JSONs found to plot.")
        return 1

    print(f"Loaded {total} result files across {len(by_type)} job types.")
    plot_two_file(by_type.get("two_file_encoding", []), args.out_dir)
    plot_multi_file(by_type.get("multi_file_encoding", []), args.out_dir)
    plot_size_asymmetry(by_type.get("size_asymmetry_sweep", []), args.out_dir)
    plot_indel_stability(by_type.get("indel_channel_stability", []), args.out_dir)
    plot_sitemap(by_type.get("sitemap_registry", []), by_type.get("sitemap_cache_hit", []), args.out_dir)
    plot_error_rate_opt(by_type.get("error_rate_optimization", []), args.out_dir)
    plot_composite_and_cnn(
        by_type.get("composite_dna_alphabet", []),
        by_type.get("cnn_dna_compression", []),
        args.out_dir,
    )
    plot_cross_job_dashboard(by_type, args.out_dir)
    plot_paradigm_comparison(by_type, args.out_dir)
    plot_web_cascade(by_type.get("web_cascade_retrieval", []), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
