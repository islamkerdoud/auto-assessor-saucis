"""
True 30-Part Full-Pipeline Analysis & Agent B2 Ablation
=======================================================
Evaluates the 30-part Full-Pipeline (with Agent B2) results and compares them
side-by-side against the Pre-B2 baseline (`comparison_progress.json` vs
`run_expert_comparison.py`).

Exports:
  - revision_eval/plots/bland_altman_30parts_full.png (300 DPI)
  - revision_eval/analyze_30_cases_full_summary.json

Usage:
  python revision_eval/analyze_30_cases_full.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVISION_DIR = Path(__file__).resolve().parent
PLOTS_DIR = REVISION_DIR / "plots"
sys.path.insert(0, str(PROJECT_ROOT))

from run_expert_comparison import TEST_CASES  # noqa: E402


# Exact 30 rows from the Full Pipeline (with Agent B2)
FULL_PIPELINE_ROWS: list[tuple[str, str, str, int, int, int]] = [
    ("Maruti Suzuki Alto", "2014", "fender", 10000, 15000, 11441),
    ("Maruti Suzuki Alto", "2014", "front-bumper", 8000, 13000, 11784),
    ("Maruti Suzuki Alto", "2014", "headlight", 6000, 12000, 16869),
    ("Renault Logan", "2015", "front-door", 40000, 70000, 70637),
    ("Renault Logan", "2015", "fender", 18000, 30000, 32461),
    ("Renault Logan", "2015", "headlight", 18000, 26000, 29000),
    ("Chevrolet Spark", "2012", "mirror", 7500, 12000, 14333),
    ("Chevrolet Spark", "2012", "tail-light", 8000, 12500, 15353),
    ("Chevrolet Spark", "2012", "windshield", 12000, 18000, 29784),
    ("Peugeot 307", "2006", "front-door", 55000, 65000, 46210),
    ("Peugeot 307", "2006", "hood", 40000, 55000, 47235),
    ("Peugeot 307", "2006", "mirror", 12000, 18000, 13104),
    ("Renault Clio 4", "2016", "front-door", 55000, 75000, 55000),
    ("Renault Clio 4", "2016", "tail-light", 18000, 28000, 21642),
    ("Renault Clio 4", "2016", "windshield", 25000, 38000, 51383),
    ("Seat Ibiza", "2017", "fender", 28000, 42000, 24791),
    ("Seat Ibiza", "2017", "headlight", 120000, 165000, 71122),
    ("Seat Ibiza", "2017", "front-bumper", 45000, 68000, 44051),
    ("Hyundai Accent", "2015", "trunk", 35000, 48000, 64433),
    ("Hyundai Accent", "2015", "front-door", 45000, 62000, 59654),
    ("Hyundai Accent", "2015", "mirror", 11000, 17500, 22529),
    ("Kia Picanto", "2015", "front-door", 42000, 58000, 58463),
    ("Kia Picanto", "2015", "windshield", 18000, 28000, 30560),
    ("Kia Picanto", "2015", "tail-light", 12000, 19000, 18832),
    ("Volkswagen Golf 7", "2018", "front-door", 140000, 200000, 151856),
    ("Volkswagen Golf 7", "2018", "hood", 90000, 160000, 93821),
    ("Volkswagen Golf 7", "2018", "fender", 35000, 60000, 50270),
    ("Toyota Hilux", "2018", "hood", 65000, 92000, 68683),
    ("Toyota Hilux", "2018", "grille", 24000, 36000, 36012),
    ("Toyota Hilux", "2018", "front-door", 75000, 105000, 69149),
]


def evaluate_rows(raw_rows: list[tuple[str, str, str, int, int, int]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for car, year, part, emin, emax, ai in raw_rows:
        emid = (emin + emax) / 2.0
        in_strict = emin <= ai <= emax
        in_1pct = (emin * 0.99) <= ai <= (emax * 1.01)
        in_10pct = (emin * 0.90) <= ai <= (emax * 1.10)
        in_20pct = (emin * 0.80) <= ai <= (emax * 1.20)

        if in_strict:
            bound_dev = 0.0
            nearest_bound = None
            bound_apd = 0.0
        elif ai < emin:
            bound_dev = float(ai - emin)
            nearest_bound = float(emin)
            bound_apd = abs(ai - emin) / emin * 100.0
        else:
            bound_dev = float(ai - emax)
            nearest_bound = float(emax)
            bound_apd = abs(ai - emax) / emax * 100.0

        diff_mid = ai - emid
        ba_mean = (ai + emid) / 2.0
        ape_mid = abs(diff_mid) / emid * 100.0
        pct_diff_ba = (diff_mid / ba_mean * 100.0) if ba_mean > 0 else 0.0

        records.append({
            "car": car,
            "year": year,
            "part": part,
            "expert_min": emin,
            "expert_max": emax,
            "expert_mid": emid,
            "ai_price_dzd": ai,
            "in_range": in_strict,
            "within_1pct": in_1pct,
            "within_10pct": in_10pct,
            "within_20pct": in_20pct,
            "bound_dev_dzd": bound_dev,
            "abs_bound_dev_dzd": abs(bound_dev),
            "bound_apd_percent": bound_apd,
            "diff_mid_dzd": diff_mid,
            "abs_diff_mid_dzd": abs(diff_mid),
            "ba_mean_dzd": ba_mean,
            "ape_mid_percent": ape_mid,
            "pct_diff_ba": pct_diff_ba,
        })

    n = len(records)
    t_crit_29 = 2.04523  # Student-t 95% two-sided for df=29

    in_cnt = sum(1 for r in records if r["in_range"])
    w1_cnt = sum(1 for r in records if r["within_1pct"])
    w10_cnt = sum(1 for r in records if r["within_10pct"])
    w20_cnt = sum(1 for r in records if r["within_20pct"])

    bound_apds = [r["bound_apd_percent"] for r in records]
    out_apds = [r["bound_apd_percent"] for r in records if not r["in_range"]]
    bound_devs = [r["abs_bound_dev_dzd"] for r in records]
    abs_diffs = [r["abs_diff_mid_dzd"] for r in records]
    diffs = [r["diff_mid_dzd"] for r in records]
    apes = [r["ape_mid_percent"] for r in records]
    pct_diffs_ba = [r["pct_diff_ba"] for r in records]

    bias = statistics.mean(diffs)
    sd_diff = statistics.stdev(diffs)
    se_bias = sd_diff / math.sqrt(n)
    bias_ci = [bias - t_crit_29 * se_bias, bias + t_crit_29 * se_bias]
    loa_dzd = [bias - 1.96 * sd_diff, bias + 1.96 * sd_diff]

    pct_bias = statistics.mean(pct_diffs_ba)
    pct_sd = statistics.stdev(pct_diffs_ba)
    pct_loa = [pct_bias - 1.96 * pct_sd, pct_bias + 1.96 * pct_sd]

    stats_dict = {
        "n": n,
        "in_range_count": in_cnt,
        "in_range_pct": round(in_cnt / n * 100.0, 2),
        "within_1pct_count": w1_cnt,
        "within_1pct_pct": round(w1_cnt / n * 100.0, 2),
        "within_10pct_count": w10_cnt,
        "within_10pct_pct": round(w10_cnt / n * 100.0, 2),
        "within_20pct_count": w20_cnt,
        "within_20pct_pct": round(w20_cnt / n * 100.0, 2),
        "mean_bound_apd_pct": round(statistics.mean(bound_apds), 2),
        "sd_bound_apd_pct": round(statistics.stdev(bound_apds), 2),
        "mean_bound_apd_out_only_pct": round(statistics.mean(out_apds), 2) if out_apds else 0.0,
        "mad_nearest_bound_dzd": round(statistics.mean(bound_devs), 2),
        "sd_nearest_bound_dzd": round(statistics.stdev(bound_devs), 2),
        "mad_midpoint_dzd": round(statistics.mean(abs_diffs), 2),
        "sd_midpoint_abs_dzd": round(statistics.stdev(abs_diffs), 2),
        "mape_midpoint_pct": round(statistics.mean(apes), 2),
        "sd_ape_midpoint_pct": round(statistics.stdev(apes), 2),
        "median_ape_midpoint_pct": round(statistics.median(apes), 2),
        "ba_bias_dzd": round(bias, 2),
        "ba_bias_95ci_dzd": [round(bias_ci[0], 2), round(bias_ci[1], 2)],
        "ba_sd_diff_dzd": round(sd_diff, 2),
        "ba_95_loa_dzd": [round(loa_dzd[0], 2), round(loa_dzd[1], 2)],
        "ba_bias_pct": round(pct_bias, 2),
        "ba_sd_pct": round(pct_sd, 2),
        "ba_95_loa_pct": [round(pct_loa[0], 2), round(pct_loa[1], 2)],
    }
    return records, stats_dict


def load_pre_b2_rows() -> list[tuple[str, str, str, int, int, int]]:
    with open(PROJECT_ROOT / "comparison_progress.json", "r", encoding="utf-8") as f:
        prog = json.load(f)
    rows = []
    for case in TEST_CASES:
        ck = f"{case['car']} ({case['year']})"
        res = prog.get(ck, {})
        for p in case["parts"]:
            rows.append((case["car"], case["year"], p["part"], p["min"], p["max"], int(res.get(p["part"], 0))))
    return rows


def plot_bland_altman(records: list[dict[str, Any]], stats_dict: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ba_means = np.array([r["ba_mean_dzd"] for r in records]) / 1000.0
    diffs_k = np.array([r["diff_mid_dzd"] for r in records]) / 1000.0
    pct_diffs = np.array([r["pct_diff_ba"] for r in records])
    in_mask = np.array([r["in_range"] for r in records])

    bias_k = stats_dict["ba_bias_dzd"] / 1000.0
    ci_low_k = stats_dict["ba_bias_95ci_dzd"][0] / 1000.0
    ci_high_k = stats_dict["ba_bias_95ci_dzd"][1] / 1000.0
    loa_low_k = stats_dict["ba_95_loa_dzd"][0] / 1000.0
    loa_high_k = stats_dict["ba_95_loa_dzd"][1] / 1000.0

    pct_bias = stats_dict["ba_bias_pct"]
    pct_loa = stats_dict["ba_95_loa_pct"]
    in_cnt = stats_dict["in_range_count"]
    n = stats_dict["n"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)

    # Panel A: Standard DZD Bland-Altman
    ax1.axhspan(ci_low_k, ci_high_k, color="#2563EB", alpha=0.12, label="95% CI of Bias")
    ax1.axhline(0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.axhline(bias_k, color="#2563EB", linestyle="-", linewidth=1.8, label=f"Bias: {bias_k:+.1f}k DZD")
    ax1.axhline(loa_high_k, color="#DC2626", linestyle="--", linewidth=1.4, label=f"+1.96 SD: {loa_high_k:+.1f}k")
    ax1.axhline(loa_low_k, color="#DC2626", linestyle="--", linewidth=1.4, label=f"-1.96 SD: {loa_low_k:+.1f}k")

    ax1.scatter(ba_means[in_mask], diffs_k[in_mask], c="#059669", s=55, edgecolors="white", linewidth=0.8, zorder=4, label=f"In Range ({in_cnt}/{n})")
    ax1.scatter(ba_means[~in_mask], diffs_k[~in_mask], c="#EA580C", marker="D", s=48, edgecolors="white", linewidth=0.8, zorder=4, label=f"Out of Range ({n - in_cnt}/{n})")

    def _short_car(car_name: str) -> str:
        parts = car_name.split()
        if parts[-1].isdigit() and len(parts) >= 2:
            return f"{parts[-2]} {parts[-1]}"
        return parts[-1]

    top_idx = np.argsort(np.abs(diffs_k))[-4:]
    offsets = [(8, -10), (8, 8), (8, -12), (8, 8)]
    for k_i, idx in enumerate(top_idx):
        r = records[idx]
        lbl = f"{_short_car(r['car'])} {r['part']}"
        dx, dy = offsets[k_i % len(offsets)]
        ax1.annotate(
            lbl,
            (ba_means[idx], diffs_k[idx]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )

    ax1.set_title("A. Bland–Altman Plot (Absolute Difference, k DZD)")
    ax1.set_xlabel("Mean of AI and Expert Midpoint Price (k DZD)")
    ax1.set_ylabel("Difference: AI − Expert Midpoint (k DZD)")
    ax1.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8, loc="lower left")

    # Panel B: Percentage Bland-Altman
    ax2.axhline(0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.axhline(pct_bias, color="#2563EB", linestyle="-", linewidth=1.8, label=f"Bias: {pct_bias:+.1f}%")
    ax2.axhline(pct_loa[1], color="#DC2626", linestyle="--", linewidth=1.4, label=f"+1.96 SD: {pct_loa[1]:+.1f}%")
    ax2.axhline(pct_loa[0], color="#DC2626", linestyle="--", linewidth=1.4, label=f"-1.96 SD: {pct_loa[0]:+.1f}%")

    ax2.scatter(ba_means[in_mask], pct_diffs[in_mask], c="#059669", s=55, edgecolors="white", linewidth=0.8, zorder=4, label=f"In Range ({in_cnt}/{n})")
    ax2.scatter(ba_means[~in_mask], pct_diffs[~in_mask], c="#EA580C", marker="D", s=48, edgecolors="white", linewidth=0.8, zorder=4, label=f"Out of Range ({n - in_cnt}/{n})")

    top_pct = np.argsort(np.abs(pct_diffs))[-4:]
    pct_offsets = [(8, -12), (8, -12), (-10, 12), (8, 8)]
    for k_i, idx in enumerate(top_pct):
        r = records[idx]
        lbl = f"{_short_car(r['car'])} {r['part']}"
        dx, dy = pct_offsets[k_i % len(pct_offsets)]
        ax2.annotate(
            lbl,
            (ba_means[idx], pct_diffs[idx]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )
    ax2.set_ylim(pct_loa[0] - 22, pct_loa[1] + 15)

    ax2.set_title("B. Percentage Bland–Altman Plot (Relative Difference)")
    ax2.set_xlabel("Mean of AI and Expert Midpoint Price (k DZD)")
    ax2.set_ylabel("(AI − Expert Midpoint) / Mean (%)")
    ax2.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8, loc="upper right")

    fig.suptitle(
        f"Full-Pipeline (with Agent B2) vs. Expert Midpoints (n = {n} parts, {in_cnt}/30 in range, {stats_dict['within_1pct_count']}/30 within ±1%)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    full_records, full_stats = evaluate_rows(FULL_PIPELINE_ROWS)
    pre_records, pre_stats = evaluate_rows(load_pre_b2_rows())

    # ── Print Full-Pipeline 30-Part Table ──
    print("=" * 136)
    print("FULL-PIPELINE (WITH AGENT B2) 30-PART EVALUATION")
    print("=" * 136)
    fmt = "{:>2} | {:<20} | {:>4} | {:<12} | {:>9} | {:>9} | {:>9} | {:>9} | {:<5} | {:>6} | {:>10} | {:>8} | {:>7}"
    print(fmt.format(
        "#", "Vehicle", "Year", "Part", "Exp Min", "Exp Max", "Exp Mid",
        "AI (DZD)", "In?", "±1%?", "Bound Dev", "BndAPD%", "MidAPE%"
    ))
    print("-" * 136)
    for i, r in enumerate(full_records, 1):
        print(fmt.format(
            i,
            r["car"][:20],
            r["year"],
            r["part"],
            f"{r['expert_min']:,}",
            f"{r['expert_max']:,}",
            f"{int(r['expert_mid']):,}",
            f"{r['ai_price_dzd']:,}",
            "YES" if r["in_range"] else "NO",
            "YES" if r["within_1pct"] else "NO",
            f"{r['bound_dev_dzd']:+,.0f}" if not r["in_range"] else "0",
            f"{r['bound_apd_percent']:.2f}",
            f"{r['ape_mid_percent']:.2f}",
        ))
    print("-" * 136)

    print("\nFULL-PIPELINE SUMMARY METRICS:")
    print(f"  Strictly within [min, max]              : {full_stats['in_range_count']} / 30 ({full_stats['in_range_pct']:.2f}%)")
    print(f"  Within ±1% of bounds                    : {full_stats['within_1pct_count']} / 30 ({full_stats['within_1pct_pct']:.2f}%)")
    print(f"  Within ±10% of bounds                   : {full_stats['within_10pct_count']} / 30 ({full_stats['within_10pct_pct']:.2f}%)")
    print(f"  Within ±20% of bounds                   : {full_stats['within_20pct_count']} / 30 ({full_stats['within_20pct_pct']:.2f}%)")
    print(f"  Mean Bound APD (all 30, in-range=0%)    : {full_stats['mean_bound_apd_pct']:.2f}% (SD = {full_stats['sd_bound_apd_pct']:.2f}%)")
    print(f"  Mean Bound APD (out-of-range only)      : {full_stats['mean_bound_apd_out_only_pct']:.2f}% (n = {30 - full_stats['in_range_count']})")
    print(f"  MAD to Nearest Bound                    : {full_stats['mad_nearest_bound_dzd']:,.2f} DZD (SD = {full_stats['sd_nearest_bound_dzd']:,.2f} DZD)")
    print(f"  MAD to Expert Midpoint                  : {full_stats['mad_midpoint_dzd']:,.2f} DZD (SD = {full_stats['sd_midpoint_abs_dzd']:,.2f} DZD)")
    print(f"  MAPE to Expert Midpoint                 : {full_stats['mape_midpoint_pct']:.2f}% (SD = {full_stats['sd_ape_midpoint_pct']:.2f}%, Median = {full_stats['median_ape_midpoint_pct']:.2f}%)")
    print(f"  Bland–Altman Bias (DZD)                 : {full_stats['ba_bias_dzd']:+,.2f} DZD (95% CI: [{full_stats['ba_bias_95ci_dzd'][0]:+,.2f}, {full_stats['ba_bias_95ci_dzd'][1]:+,.2f}])")
    print(f"  Bland–Altman SD & 95% LoA (DZD)         : SD = {full_stats['ba_sd_diff_dzd']:,.2f}, LoA = [{full_stats['ba_95_loa_dzd'][0]:+,.2f}, {full_stats['ba_95_loa_dzd'][1]:+,.2f}] DZD")
    print(f"  Bland–Altman Bias & 95% LoA (% of Mean) : Bias = {full_stats['ba_bias_pct']:+.2f}%, SD = {full_stats['ba_sd_pct']:.2f}%, LoA = [{full_stats['ba_95_loa_pct'][0]:+.2f}%, {full_stats['ba_95_loa_pct'][1]:+.2f}%]")

    # ── Side-by-side Ablation Table ──
    print("\n### Ablation Table: Pre-B2 (`comparison_progress.json`) vs. Full Pipeline (with Agent B2)\n")
    print("| Metric | Pre-B2 (Agent B + C only) | Full Pipeline (+ Agent B2) | Delta / Improvement |")
    print("|---|---:|---:|---:|")
    print(f"| Strictly Within `[min, max]` | {pre_stats['in_range_count']}/30 ({pre_stats['in_range_pct']:.2f}%) | {full_stats['in_range_count']}/30 ({full_stats['in_range_pct']:.2f}%) | +{full_stats['in_range_count'] - pre_stats['in_range_count']} parts (+{full_stats['in_range_pct'] - pre_stats['in_range_pct']:.2f} pp) |")
    print(f"| Within ±1% of Bounds | {pre_stats['within_1pct_count']}/30 ({pre_stats['within_1pct_pct']:.2f}%) | {full_stats['within_1pct_count']}/30 ({full_stats['within_1pct_pct']:.2f}%) | +{full_stats['within_1pct_count'] - pre_stats['within_1pct_count']} parts (+{full_stats['within_1pct_pct'] - pre_stats['within_1pct_pct']:.2f} pp) |")
    print(f"| Within ±10% of Bounds | {pre_stats['within_10pct_count']}/30 ({pre_stats['within_10pct_pct']:.2f}%) | {full_stats['within_10pct_count']}/30 ({full_stats['within_10pct_pct']:.2f}%) | +{full_stats['within_10pct_count'] - pre_stats['within_10pct_count']} parts (+{full_stats['within_10pct_pct'] - pre_stats['within_10pct_pct']:.2f} pp) |")
    print(f"| Within ±20% of Bounds | {pre_stats['within_20pct_count']}/30 ({pre_stats['within_20pct_pct']:.2f}%) | {full_stats['within_20pct_count']}/30 ({full_stats['within_20pct_pct']:.2f}%) | +{full_stats['within_20pct_count'] - pre_stats['within_20pct_count']} parts (+{full_stats['within_20pct_pct'] - pre_stats['within_20pct_pct']:.2f} pp) |")
    print(f"| Mean Bound APD (all 30) | {pre_stats['mean_bound_apd_pct']:.2f}% (SD {pre_stats['sd_bound_apd_pct']:.2f}%) | {full_stats['mean_bound_apd_pct']:.2f}% (SD {full_stats['sd_bound_apd_pct']:.2f}%) | {full_stats['mean_bound_apd_pct'] - pre_stats['mean_bound_apd_pct']:+.2f} pp |")
    print(f"| MAD to Nearest Bound (DZD) | {pre_stats['mad_nearest_bound_dzd']:,.2f} | {full_stats['mad_nearest_bound_dzd']:,.2f} | {full_stats['mad_nearest_bound_dzd'] - pre_stats['mad_nearest_bound_dzd']:+,.2f} DZD |")
    print(f"| MAD to Midpoint (DZD) | {pre_stats['mad_midpoint_dzd']:,.2f} | {full_stats['mad_midpoint_dzd']:,.2f} | {full_stats['mad_midpoint_dzd'] - pre_stats['mad_midpoint_dzd']:+,.2f} DZD |")
    print(f"| MAPE to Midpoint (%) | {pre_stats['mape_midpoint_pct']:.2f}% (SD {pre_stats['sd_ape_midpoint_pct']:.2f}%) | {full_stats['mape_midpoint_pct']:.2f}% (SD {full_stats['sd_ape_midpoint_pct']:.2f}%) | {full_stats['mape_midpoint_pct'] - pre_stats['mape_midpoint_pct']:+.2f} pp |")
    print(f"| Bland–Altman Bias (DZD) | {pre_stats['ba_bias_dzd']:+,.2f} | {full_stats['ba_bias_dzd']:+,.2f} | {abs(full_stats['ba_bias_dzd']) - abs(pre_stats['ba_bias_dzd']):+,.2f} |bias| |")
    print(f"| Bland–Altman 95% LoA (DZD) | [{pre_stats['ba_95_loa_dzd'][0]:+,.0f}, {pre_stats['ba_95_loa_dzd'][1]:+,.0f}] | [{full_stats['ba_95_loa_dzd'][0]:+,.0f}, {full_stats['ba_95_loa_dzd'][1]:+,.0f}] | Narrowed SD {pre_stats['ba_sd_diff_dzd']:,.0f} → {full_stats['ba_sd_diff_dzd']:,.0f} |")
    print(f"| Bland–Altman Bias (%) | {pre_stats['ba_bias_pct']:+.2f}% | {full_stats['ba_bias_pct']:+.2f}% | {full_stats['ba_bias_pct'] - pre_stats['ba_bias_pct']:+.2f} pp |")
    print(f"| Bland–Altman 95% LoA (%) | [{pre_stats['ba_95_loa_pct'][0]:+.2f}%, {pre_stats['ba_95_loa_pct'][1]:+.2f}%] | [{full_stats['ba_95_loa_pct'][0]:+.2f}%, {full_stats['ba_95_loa_pct'][1]:+.2f}%] | Narrowed SD {pre_stats['ba_sd_pct']:.2f}% → {full_stats['ba_sd_pct']:.2f}% |")

    plot_path = PLOTS_DIR / "bland_altman_30parts_full.png"
    plot_bland_altman(full_records, full_stats, plot_path)
    print(f"\nSaved 300-DPI Full-Pipeline Bland–Altman plot -> {plot_path}")

    out_json = REVISION_DIR / "analyze_30_cases_full_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pre_b2_summary": pre_stats,
                "full_pipeline_summary": full_stats,
                "full_pipeline_parts": full_records,
                "pre_b2_parts": pre_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved JSON summary -> {out_json}")


if __name__ == "__main__":
    main()
