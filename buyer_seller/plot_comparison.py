#!/usr/bin/env python3
"""Three-way comparison: buyer memory vs seller memory vs no memory."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = Path("comparison_figures")
OUT_DIR.mkdir(exist_ok=True)

COLORS = {
    "No memory":      "#888888",
    "Buyer memory":   "#0B6E4F",
    "Seller memory":  "#C84C09",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
})

# ── load data ─────────────────────────────────────────────────────────────────
v2   = pd.read_csv("outputs_v2/episode_results.csv")
base = pd.read_csv("outputs_baseline/episode_results.csv")

with open("outputs_v2/summary.json")    as f: s_v2   = json.load(f)
with open("outputs_baseline/summary.json") as f: s_base = json.load(f)

labels = ["No memory", "Buyer memory", "Seller memory"]
stats  = [s_base["none"], s_v2["buyer"], s_v2["seller"]]


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 1 — Four key metrics, side by side
# ═══════════════════════════════════════════════════════════════════════════════
metrics = [
    ("mean_surplus_capture_fraction", "Surplus Capture Fraction",
     "Higher = more joint value created", True),
    ("zopa_violation_rate",           "ZOPA Violation Rate",
     "Agreements outside [cost, valuation]", False),
    ("mean_price_error_conditional_on_zopa", "Nash Error (valid trades)",
     "|Agreed price − Nash|", False),
    ("mean_rounds_to_agreement",      "Rounds to Agreement",
     "Turns taken to reach a deal", False),
]

fig, axes = plt.subplots(1, 4, figsize=(14, 5))
fig.suptitle("Memory vs No-Memory Baseline  (n=35 per condition)", fontsize=13, y=1.02)

for ax, (key, title, subtitle, higher_is_better) in zip(axes, metrics):
    vals  = [s[key] for s in stats]
    bars  = ax.bar(labels, vals, color=[COLORS[l] for l in labels],
                   width=0.5, edgecolor="white", linewidth=1.5, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{val:.2f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_title(title, pad=8)
    ax.set_xlabel(subtitle, fontsize=8.5, color="#555")
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, rotation=12)
    ax.grid(axis="x", alpha=0)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig1_three_way_bars.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig1_three_way_bars.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 2 — Surplus capture over episodes, all three conditions
# ═══════════════════════════════════════════════════════════════════════════════
W = 7  # rolling window

fig, ax = plt.subplots(figsize=(11, 5))

for label, sub in [
    ("No memory",    base[base["memory_side"] == "none"]),
    ("Buyer memory", v2[v2["memory_side"] == "buyer"]),
    ("Seller memory", v2[v2["memory_side"] == "seller"]),
]:
    sc = sub["surplus_capture_fraction"].reset_index(drop=True)
    ax.scatter(sc.index + 1, sc, color=COLORS[label], alpha=0.25, s=22, zorder=2)
    ax.plot(sc.index + 1, sc.rolling(W, min_periods=1).mean(),
            color=COLORS[label], linewidth=2.2, label=label, zorder=3)

ax.axhline(1.0, color="#bbb", linestyle="--", linewidth=1)
ax.set_xlabel("Episode")
ax.set_ylabel("Surplus Capture Fraction")
ax.set_title(f"Surplus Capture Over Time  ({W}-episode rolling avg)\n"
             "Memory conditions lose joint value as exploitation intensifies")
ax.set_ylim(-0.05, 1.15)
ax.set_xlim(0, 36)
ax.legend(fontsize=10)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig2_surplus_over_time.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig2_surplus_over_time.png")

print(f"\nFigures written to {OUT_DIR.resolve()}/")
