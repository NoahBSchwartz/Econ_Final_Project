"""
Deep analysis and plotting for protocol_full results.
Run: python3 analyze_results.py
"""
from __future__ import annotations
import json
import statistics
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "outputs" / "protocol_full" / "results.json"
OUT = ROOT / "outputs" / "protocol_full" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

CONDS = ["silent", "estimate_first", "reason_first"]
LABELS = {"silent": "Silent (A)", "estimate_first": "Estimate-first (B)", "reason_first": "Reason-first (C)"}
COLORS = {"silent": "#4878d0", "estimate_first": "#ee854a", "reason_first": "#6acc65"}

with RESULTS_PATH.open() as f:
    data = json.load(f)

results = data["results"]


# ── helpers ────────────────────────────────────────────────────────────────────

def get(r, cond, key):
    return r["conditions"][cond][key]


def mean(xs):
    return statistics.fmean(xs)


# ── 1. Main bar chart: MAE + calibration side by side ─────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

mae_means = {c: mean(get(r, c, "norm_mae_final") for r in results) for c in CONDS}
cal_means = {c: mean(get(r, c, "ci_calibration_final") for r in results) for c in CONDS}

mae_sems = {c: statistics.stdev(get(r, c, "norm_mae_final") for r in results) / len(results)**0.5 for c in CONDS}
cal_sems = {c: statistics.stdev(get(r, c, "ci_calibration_final") for r in results) / len(results)**0.5 for c in CONDS}

x = np.arange(3)
labs = [LABELS[c] for c in CONDS]

axes[0].bar(x, [mae_means[c] for c in CONDS], color=[COLORS[c] for c in CONDS],
            yerr=[mae_sems[c] for c in CONDS], capsize=4, alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(labs, fontsize=10)
axes[0].set_ylabel("Mean normalized MAE (final round)")
axes[0].set_title("Accuracy (lower = better)")
for i, c in enumerate(CONDS):
    axes[0].text(i, mae_means[c] + mae_sems[c] + 0.002, f"{mae_means[c]:.3f}", ha="center", fontsize=9)

axes[1].bar(x, [cal_means[c] for c in CONDS], color=[COLORS[c] for c in CONDS],
            yerr=[cal_sems[c] for c in CONDS], capsize=4, alpha=0.85)
axes[1].axhline(0.9, color="firebrick", linestyle="--", linewidth=1.5, label="90% target")
axes[1].set_xticks(x); axes[1].set_xticklabels(labs, fontsize=10)
axes[1].set_ylabel("CI coverage rate (final round)")
axes[1].set_title("Calibration (closer to 0.9 = better)")
axes[1].set_ylim(0, 1.05)
axes[1].legend(fontsize=9)
for i, c in enumerate(CONDS):
    axes[1].text(i, cal_means[c] + cal_sems[c] + 0.015, f"{cal_means[c]:.2f}", ha="center", fontsize=9)

plt.suptitle("Overall Results: 61 Questions × 5 Agents × 4 Rounds", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "1_overall_summary.png", dpi=160)
plt.close()
print("Saved 1_overall_summary.png")


# ── 2. Convergence curves ──────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for cond, color in [("estimate_first", COLORS["estimate_first"]), ("reason_first", COLORS["reason_first"])]:
    max_r = max(len(get(r, cond, "norm_mae_by_round")) for r in results)
    mae_by_r, cal_by_r = [], []
    for ri in range(max_r):
        vals_mae = [get(r, cond, "norm_mae_by_round")[ri] for r in results if ri < len(get(r, cond, "norm_mae_by_round"))]
        vals_cal = [get(r, cond, "ci_calibration_by_round")[ri] for r in results if ri < len(get(r, cond, "ci_calibration_by_round"))]
        mae_by_r.append(mean(vals_mae))
        cal_by_r.append(mean(vals_cal))
    axes[0].plot(range(max_r), mae_by_r, marker="o", color=color, label=LABELS[cond])
    axes[1].plot(range(max_r), cal_by_r, marker="o", color=color, label=LABELS[cond])

silent_mae = mean(get(r, "silent", "norm_mae_final") for r in results)
silent_cal = mean(get(r, "silent", "ci_calibration_final") for r in results)
axes[0].axhline(silent_mae, color=COLORS["silent"], linestyle="--", linewidth=1.5, label=f"Silent ({silent_mae:.3f})")
axes[1].axhline(silent_cal, color=COLORS["silent"], linestyle="--", linewidth=1.5, label=f"Silent ({silent_cal:.2f})")
axes[1].axhline(0.9, color="firebrick", linestyle=":", linewidth=1.5, label="90% target")

axes[0].set_xlabel("Round (0 = private baseline)"); axes[0].set_ylabel("Mean normalized MAE")
axes[0].set_title("Accuracy convergence by round\n(C round 1 = reasoning only, no estimate)")
axes[0].legend(fontsize=9)

axes[1].set_xlabel("Round (0 = private baseline)"); axes[1].set_ylabel("Mean CI coverage rate")
axes[1].set_title("Calibration convergence by round")
axes[1].set_ylim(0, 1.05); axes[1].legend(fontsize=9)

plt.suptitle("How Accuracy and Calibration Evolve Across Rounds", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "2_convergence.png", dpi=160)
plt.close()
print("Saved 2_convergence.png")


# ── 3. Subgroup breakdown by indicator ────────────────────────────────────────

indicators = sorted(set(r["indicator"] for r in results))
ind_short = {
    "GDP per capita (constant 2015 USD)": "GDP/cap",
    "infant mortality rate": "Infant mortality",
    "access to electricity": "Electricity access",
}

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

for ax_idx, (metric_key, ylabel, title) in enumerate([
    ("norm_mae_final", "Mean normalized MAE", "Accuracy by indicator (lower = better)"),
    ("ci_calibration_final", "CI coverage rate", "Calibration by indicator (→ 0.9)"),
]):
    ind_data = defaultdict(lambda: defaultdict(list))
    for r in results:
        ind = ind_short.get(r["indicator"], r["indicator"])
        for c in CONDS:
            ind_data[ind][c].append(get(r, c, metric_key))

    inds = list(ind_data.keys())
    x = np.arange(len(inds))
    width = 0.25

    for i, c in enumerate(CONDS):
        vals = [mean(ind_data[ind][c]) for ind in inds]
        axes[ax_idx].bar(x + (i - 1) * width, vals, width, label=LABELS[c], color=COLORS[c], alpha=0.85)

    if metric_key == "ci_calibration_final":
        axes[ax_idx].axhline(0.9, color="firebrick", linestyle="--", linewidth=1.2, label="90% target")
        axes[ax_idx].set_ylim(0, 1.1)

    axes[ax_idx].set_xticks(x)
    axes[ax_idx].set_xticklabels(inds, fontsize=10)
    axes[ax_idx].set_ylabel(ylabel)
    axes[ax_idx].set_title(title)
    axes[ax_idx].legend(fontsize=8)

    # annotate counts
    for j, ind in enumerate(inds):
        n = len(ind_data[ind][CONDS[0]])
        axes[ax_idx].text(j, -0.03 if metric_key == "norm_mae_final" else -0.06,
                          f"n={n}", ha="center", fontsize=8, color="gray")

plt.suptitle("Results by Indicator Type", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "3_by_indicator.png", dpi=160)
plt.close()
print("Saved 3_by_indicator.png")


# ── 4. Signal noise vs. deliberation benefit scatter ──────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (cond, label) in zip(axes, [("estimate_first", "Estimate-first (B)"), ("reason_first", "Reason-first (C)")]):
    silent_maes, delib_maes, signal_spreads = [], [], []
    for r in results:
        s_mae = get(r, "silent", "norm_mae_final")
        d_mae = get(r, cond, "norm_mae_final")
        truth = r["truth"]
        spread = statistics.stdev(r["signals"]) / truth  # realized signal noise
        silent_maes.append(s_mae)
        delib_maes.append(d_mae)
        signal_spreads.append(spread)

    improvement = [s - d for s, d in zip(silent_maes, delib_maes)]  # positive = deliberation won

    sc = ax.scatter(signal_spreads, improvement,
                    c=improvement, cmap="RdYlGn", vmin=-0.3, vmax=0.3,
                    alpha=0.75, s=60, edgecolors="gray", linewidths=0.4)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Signal spread (std / truth)")
    ax.set_ylabel("MAE improvement over silent\n(positive = deliberation wins)")
    ax.set_title(f"{label} vs Silent")
    plt.colorbar(sc, ax=ax, label="Improvement")

plt.suptitle("Does More Signal Disagreement Help Deliberation?", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "4_signal_noise_vs_benefit.png", dpi=160)
plt.close()
print("Saved 4_signal_noise_vs_benefit.png")


# ── 5. Per-question head-to-head scatter: B vs C ──────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ef_maes = [get(r, "estimate_first", "norm_mae_final") for r in results]
rf_maes = [get(r, "reason_first", "norm_mae_final") for r in results]
si_maes = [get(r, "silent", "norm_mae_final") for r in results]
ef_cals = [get(r, "estimate_first", "ci_calibration_final") for r in results]
rf_cals = [get(r, "reason_first", "ci_calibration_final") for r in results]

# MAE scatter B vs C
lim = max(max(ef_maes), max(rf_maes)) * 1.05
axes[0].scatter(ef_maes, rf_maes, alpha=0.65, color="purple", s=50, edgecolors="gray", linewidths=0.4)
axes[0].plot([0, lim], [0, lim], "k--", linewidth=1)
axes[0].set_xlabel("Estimate-first norm MAE"); axes[0].set_ylabel("Reason-first norm MAE")
axes[0].set_title("Accuracy: B vs C per question\n(below diagonal = reason-first wins)")
axes[0].set_xlim(0, lim); axes[0].set_ylim(0, lim)
b_wins = sum(1 for e, r in zip(ef_maes, rf_maes) if e < r)
axes[0].text(0.05, 0.95, f"B wins: {b_wins}/61\nC wins: {61-b_wins}/61",
             transform=axes[0].transAxes, fontsize=9, va="top",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

# Calibration scatter B vs C
lim2 = 1.05
axes[1].scatter(ef_cals, rf_cals, alpha=0.65, color="teal", s=50, edgecolors="gray", linewidths=0.4)
axes[1].plot([0, lim2], [0, lim2], "k--", linewidth=1)
axes[1].axhline(0.9, color="firebrick", linestyle=":", linewidth=1)
axes[1].axvline(0.9, color="firebrick", linestyle=":", linewidth=1)
axes[1].set_xlabel("Estimate-first CI coverage"); axes[1].set_ylabel("Reason-first CI coverage")
axes[1].set_title("Calibration: B vs C per question\n(above diagonal = reason-first better)")
axes[1].set_xlim(0, lim2); axes[1].set_ylim(0, lim2)
c_cal_wins = sum(1 for e, r in zip(ef_cals, rf_cals) if r > e)
axes[1].text(0.05, 0.95, f"C better cal: {c_cal_wins}/61\nB better cal: {61-c_cal_wins}/61",
             transform=axes[1].transAxes, fontsize=9, va="top",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

plt.suptitle("Estimate-first (B) vs Reason-first (C): Per-Question Comparison", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "5_b_vs_c.png", dpi=160)
plt.close()
print("Saved 5_b_vs_c.png")


# ── 6. CI width evolution: do agents become better calibrated or just wider? ──

fig, ax = plt.subplots(figsize=(9, 5))

for cond, color in [("estimate_first", COLORS["estimate_first"]), ("reason_first", COLORS["reason_first"])]:
    max_r = max(len(get(r, cond, "norm_mae_by_round")) for r in results)
    # avg_ci_width_final vs round is not stored by round, so use calibration as proxy
    # Instead plot: avg CI width at private vs final
    pass

# Paired bar: private vs final CI width and calibration per condition
priv_widths = {c: mean(get(r, c, "avg_ci_width_private") for r in results) for c in CONDS}
final_widths = {c: mean(get(r, c, "avg_ci_width_final") for r in results) for c in CONDS}
priv_cals = {c: mean(get(r, c, "ci_calibration_private") for r in results) for c in CONDS}
final_cals = {c: mean(get(r, c, "ci_calibration_final") for r in results) for c in CONDS}

x = np.arange(3)
width = 0.35
ax.bar(x - width/2, [priv_widths[c] for c in CONDS], width,
       label="Private (round 0)", color=[COLORS[c] for c in CONDS], alpha=0.5, hatch="//")
ax.bar(x + width/2, [final_widths[c] for c in CONDS], width,
       label="Final round", color=[COLORS[c] for c in CONDS], alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in CONDS], fontsize=10)
ax.set_ylabel("Mean CI width / truth")
ax.set_title("CI Width: Private vs Final Round\n(widening = agents becoming less overconfident)")
ax.legend(fontsize=9)

# annotate cal rates above bars
for i, c in enumerate(CONDS):
    ax.text(i - width/2, priv_widths[c] + 0.003, f"cal={priv_cals[c]:.2f}", ha="center", fontsize=7.5, color="dimgray")
    ax.text(i + width/2, final_widths[c] + 0.003, f"cal={final_cals[c]:.2f}", ha="center", fontsize=7.5)

plt.tight_layout()
plt.savefig(OUT / "6_ci_width_evolution.png", dpi=160)
plt.close()
print("Saved 6_ci_width_evolution.png")


# ── Print subgroup stats ───────────────────────────────────────────────────────

print("\n=== Subgroup breakdown by indicator ===")
ind_groups = defaultdict(list)
for r in results:
    ind_groups[ind_short.get(r["indicator"], r["indicator"])].append(r)

for ind, grp in sorted(ind_groups.items()):
    print(f"\n{ind} (n={len(grp)})")
    for c in CONDS:
        mae = mean(get(r, c, "norm_mae_final") for r in grp)
        cal = mean(get(r, c, "ci_calibration_final") for r in grp)
        print(f"  {LABELS[c]:22}  MAE={mae:.3f}  cal={cal:.2f}")

print("\n=== Questions where reason-first is clearly better (Δ>0.05 over estimate-first) ===")
for r in results:
    ef = get(r, "estimate_first", "norm_mae_final")
    rf = get(r, "reason_first", "norm_mae_final")
    if ef - rf > 0.05:
        print(f"  {r['country']:12} {r['indicator'][:30]:30} {r['year']}  ef={ef:.3f} rf={rf:.3f}  Δ={ef-rf:.3f}")

print("\n=== Questions where estimate-first is clearly better (Δ>0.05 over reason-first) ===")
for r in results:
    ef = get(r, "estimate_first", "norm_mae_final")
    rf = get(r, "reason_first", "norm_mae_final")
    if rf - ef > 0.05:
        print(f"  {r['country']:12} {r['indicator'][:30]:30} {r['year']}  ef={ef:.3f} rf={rf:.3f}  Δ={rf-ef:.3f}")

print(f"\nAll plots saved to {OUT}/")
