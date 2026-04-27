#!/usr/bin/env python3
"""
Single summary figure: the value of agent memory.

Story: without memory, buyers are at a structural disadvantage — they anchor
near their valuation and the seller captures most surplus. Memory lets the
buyer correct this. For sellers, memory adds little because they already
dominate fresh opponents.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path("comparison_figures")
OUT_DIR.mkdir(exist_ok=True)

BUYER_COLOR  = "#0B6E4F"
SELLER_COLOR = "#C84C09"
BASE_COLOR   = "#888888"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
})

base = pd.read_csv("outputs_baseline/episode_results.csv")
v2   = pd.read_csv("outputs_v2/episode_results.csv")

# ── payoff shares ─────────────────────────────────────────────────────────────
valid_base = base[(base["total_surplus"] > 0) & ~base["zopa_violation"]]
base_buyer_shares  = valid_base["buyer_payoff"]  / valid_base["total_surplus"]
base_seller_shares = valid_base["seller_payoff"] / valid_base["total_surplus"]

bm_shares = v2[v2["memory_side"] == "buyer"]["memory_side_payoff_share"].dropna()
sm_shares = v2[v2["memory_side"] == "seller"]["memory_side_payoff_share"].dropna()

def ci95(series):
    n = len(series)
    se = series.std() / np.sqrt(n)
    return se * stats.t.ppf(0.975, df=n - 1)

groups = {
    "Buyer\n(no memory)":   base_buyer_shares,
    "Buyer\n(with memory)": bm_shares,
    "Seller\n(no memory)":  base_seller_shares,
    "Seller\n(with memory)": sm_shares,
}
colors = [BASE_COLOR, BUYER_COLOR, BASE_COLOR, SELLER_COLOR]
means  = [s.mean() for s in groups.values()]
cis    = [ci95(s)  for s in groups.values()]

# ── p-values vs baseline ──────────────────────────────────────────────────────
_, p_buyer  = stats.ttest_ind(bm_shares, base_buyer_shares,  equal_var=False)
_, p_seller = stats.ttest_ind(sm_shares, base_seller_shares, equal_var=False)

# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5),
                         gridspec_kw={"width_ratios": [1.1, 1]})
fig.suptitle("The Value of Agent Memory in Bilateral Negotiation",
             fontsize=14, fontweight="bold", y=1.02)

# ── Left panel: grouped bar chart ─────────────────────────────────────────────
ax = axes[0]
x  = np.array([0, 0.7, 1.7, 2.4])
bars = ax.bar(x, means, width=0.55, color=colors,
              edgecolor="white", linewidth=1.5, zorder=3)
ax.errorbar(x, means, yerr=cis, fmt="none", color="#333",
            capsize=5, capthick=1.5, linewidth=1.5, zorder=4)

# bracket + delta arrow for buyer
dy_b = means[1] - means[0]
ax.annotate("", xy=(x[1], means[1] + 0.03), xytext=(x[0], means[0] + 0.03),
            arrowprops=dict(arrowstyle="<->", color=BUYER_COLOR, lw=1.8))
ax.text((x[0] + x[1]) / 2, max(means[0], means[1]) + 0.07,
        f"+{dy_b:.2f}\np={'<0.001' if p_buyer < 0.001 else f'{p_buyer:.3f}'}",
        ha="center", fontsize=9, color=BUYER_COLOR, fontweight="bold")

# bracket + delta arrow for seller
dy_s = means[3] - means[2]
ax.annotate("", xy=(x[3], means[3] + 0.03), xytext=(x[2], means[2] + 0.03),
            arrowprops=dict(arrowstyle="<->", color=SELLER_COLOR, lw=1.8))
ax.text((x[2] + x[3]) / 2, max(means[2], means[3]) + 0.07,
        f"{dy_s:+.2f}\np={p_seller:.2f}",
        ha="center", fontsize=9, color=SELLER_COLOR, fontweight="bold")

# value labels
for bar, val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() - 0.06, f"{val:.2f}",
            ha="center", va="top", fontsize=10.5,
            fontweight="bold", color="white")

ax.axhline(0.5, color="#aaa", linestyle="--", linewidth=1.2, label="50% (Nash equal split)")
ax.set_xticks(x)
ax.set_xticklabels(groups.keys(), fontsize=10)
ax.set_ylabel("Share of Total Surplus Captured")
ax.set_ylim(0, 1.15)
ax.set_title("Memory Effect by Role\n"
             "Huge gain for buyer; negligible for seller (already dominant)")
ax.legend(fontsize=9, loc="upper right")

# ── Right panel: learning trajectory ─────────────────────────────────────────
ax2 = axes[1]
W = 7

for sub, label, color, side in [
    (v2[v2["memory_side"] == "buyer"],  "Buyer memory",  BUYER_COLOR,  "buyer"),
    (v2[v2["memory_side"] == "seller"], "Seller memory", SELLER_COLOR, "seller"),
]:
    shares = sub["memory_side_payoff_share"].fillna(0).reset_index(drop=True)
    ax2.scatter(shares.index + 1, shares, color=color, alpha=0.2, s=20, zorder=2)
    ax2.plot(shares.index + 1, shares.rolling(W, min_periods=1).mean(),
             color=color, linewidth=2.2, label=label, zorder=3)

# baseline bands for each role
ax2.axhspan(base_buyer_shares.mean() - ci95(base_buyer_shares),
            base_buyer_shares.mean() + ci95(base_buyer_shares),
            alpha=0.12, color=BUYER_COLOR, label="Buyer no-memory baseline (95% CI)")
ax2.axhline(base_buyer_shares.mean(), color=BUYER_COLOR,
            linewidth=1, linestyle=":", alpha=0.6)

ax2.axhspan(base_seller_shares.mean() - ci95(base_seller_shares),
            base_seller_shares.mean() + ci95(base_seller_shares),
            alpha=0.12, color=SELLER_COLOR, label="Seller no-memory baseline (95% CI)")
ax2.axhline(base_seller_shares.mean(), color=SELLER_COLOR,
            linewidth=1, linestyle=":", alpha=0.6)

ax2.axhline(0.5, color="#aaa", linestyle="--", linewidth=1.2)
ax2.set_xlabel("Episode")
ax2.set_ylabel("Memory Agent's Share of Surplus")
ax2.set_ylim(-0.05, 1.1)
ax2.set_xlim(0.5, 35.5)
ax2.set_title("Learning Trajectory\n"
              "Buyer memory rises sharply above its baseline; seller already high")
ax2.legend(fontsize=8.5, loc="center right")

plt.tight_layout()
fig.savefig(OUT_DIR / "fig_memory_value_summary.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig_memory_value_summary.png")
