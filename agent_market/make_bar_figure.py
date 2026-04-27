"""
Clean bar chart for paper.
"""
from __future__ import annotations
import json, statistics
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/protocol_full/analysis")
with open("outputs/protocol_full/results.json") as f:
    data = json.load(f)
results = data["results"]

CONDS  = ["silent", "estimate_first", "reason_first"]
LABELS = ["Silent\n(A)", "Estimate-\nfirst (B)", "Reason-\nfirst (C)"]
COLORS = ["#4878d0", "#ee854a", "#6acc65"]

def vals(key, cond):
    return [r["conditions"][cond][key] for r in results]

mae_m  = [statistics.fmean(vals("norm_mae_final",        c)) for c in CONDS]
mae_se = [statistics.stdev(vals("norm_mae_final",        c)) / len(results)**0.5 for c in CONDS]
cal_m  = [statistics.fmean(vals("ci_calibration_final",  c)) for c in CONDS]
cal_se = [statistics.stdev(vals("ci_calibration_final",  c)) / len(results)**0.5 for c in CONDS]

plt.rcParams.update({"font.family": "serif", "font.size": 15})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
x = np.arange(3)

for ax, means, sems, ylabel, title, ylim, show_target in [
    (axes[0], mae_m, mae_se, "Norm. MAE", "Accuracy  (lower = better)", (0, 0.155), False),
    (axes[1], cal_m, cal_se, "CI coverage", "Calibration  (target = 0.90)", (0, 1.05), True),
]:
    bars = ax.bar(x, means, yerr=sems, capsize=5, color=COLORS, alpha=0.88,
                  error_kw=dict(lw=1.8, capthick=1.8))
    for i, (m, s) in enumerate(zip(means, sems)):
        ax.text(i, m + s + (0.003 if not show_target else 0.018),
                f"{m:.2f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
    if show_target:
        ax.axhline(0.9, color="firebrick", linestyle="--", lw=1.8, label="90% target")
        ax.legend(fontsize=12, frameon=False)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=15, pad=8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout(pad=1.5)
plt.savefig(OUT / "bar_chart.pdf", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "bar_chart.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved → {OUT}/bar_chart.{{pdf,png}}")
