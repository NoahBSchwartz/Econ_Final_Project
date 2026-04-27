#!/usr/bin/env python3
"""
Generates publication-style figures from the run_10x10 experiment.

Findings illustrated:
  - Memory agents reach agreement faster (2.4 vs 3.7 rounds)
  - Memory agents land closer to Nash equilibrium (error 12.4 vs 23.9)
  - Memory-induced anchoring causes ZOPA violations (surplus capture 0.7 vs 0.9)
"""
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("run_10x10")
OUT_DIR = Path("old_experiment_figures")
OUT_DIR.mkdir(exist_ok=True)

MEMORY_COLOR = "#0B6E4F"
MEMLESS_COLOR = "#C84C09"
NASH_COLOR = "#555555"
ZOPA_VIOLATION_COLOR = "#d62728"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

df = pd.read_csv(DATA_DIR / "episode_results.csv")
with open(DATA_DIR / "summary.json") as f:
    summary = json.load(f)

mem = df[df["condition"] == "memory"].copy().reset_index(drop=True)
mls = df[df["condition"] == "memoryless"].copy().reset_index(drop=True)
mem["zopa_ok"] = (mem["agreed_price"] >= mem["cost"]) & (mem["agreed_price"] <= mem["valuation"])


# ── Figure 1: Three-metric bar comparison ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.suptitle("Memory vs Memoryless: Key Negotiation Metrics  (n=10 per condition)", fontsize=14, y=1.01)

bar_kw = dict(width=0.4, edgecolor="white", linewidth=1.5, zorder=3)

metrics = [
    ("mean_price_error_from_nash", "Mean |Agreed Price − Nash|", "Lower = closer to equilibrium"),
    ("mean_rounds_to_agreement", "Mean Rounds to Agreement", "Lower = faster convergence"),
    ("mean_surplus_capture_fraction", "Mean Surplus Capture Fraction", "Higher = more total value captured"),
]

for ax, (key, title, subtitle) in zip(axes, metrics):
    mem_val = summary["memory"][key]
    mls_val = summary["memoryless"][key]
    bars = ax.bar(["Memory", "Memoryless"], [mem_val, mls_val],
                  color=[MEMORY_COLOR, MEMLESS_COLOR], **bar_kw)
    for bar, val in zip(bars, [mem_val, mls_val]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015 * max(mem_val, mls_val),
                f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel(subtitle, fontsize=9, color="#555555")
    ax.set_ylim(0, max(mem_val, mls_val) * 1.3)
    ax.grid(axis="x", alpha=0)

# Annotate surplus capture to flag the ZOPA-violation nuance
axes[2].annotate(
    "Memory: 3/10 episodes\nhad ZOPA violations\n(price outside [cost, val])",
    xy=(0, summary["memory"]["mean_surplus_capture_fraction"]),
    xytext=(0.55, 0.45),
    fontsize=8, color=ZOPA_VIOLATION_COLOR,
    arrowprops=dict(arrowstyle="->", color=ZOPA_VIOLATION_COLOR, lw=1.2),
)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig1_metric_comparison.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig1_metric_comparison.png")


# ── Figure 2: Agreed price vs Nash price per episode ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
fig.suptitle("Agreed Price vs Nash Equilibrium — Episode by Episode", fontsize=14, y=1.01)

for ax, sub, label, color in [
    (axes[0], mem, "Memory", MEMORY_COLOR),
    (axes[1], mls, "Memoryless", MEMLESS_COLOR),
]:
    eps = sub["episode_index"]
    ax.plot(eps, sub["nash_price"], color=NASH_COLOR, linewidth=1.5, linestyle="--",
            label="Nash price", zorder=2)

    # Normal in-ZOPA agreements
    if label == "Memory":
        ok = sub[sub["zopa_ok"]]
        bad = sub[~sub["zopa_ok"]]
        ax.scatter(ok["episode_index"], ok["agreed_price"], color=color, s=70, zorder=4,
                   label="Agreed (valid)", edgecolors="white", linewidth=0.8)
        ax.scatter(bad["episode_index"], bad["agreed_price"], color=ZOPA_VIOLATION_COLOR, s=90,
                   marker="X", zorder=5, label="ZOPA violation", edgecolors="white", linewidth=0.8)
        # Shade ZOPA band
        for _, row in sub.iterrows():
            ax.fill_between([row["episode_index"] - 0.35, row["episode_index"] + 0.35],
                            row["cost"], row["valuation"], alpha=0.07, color=color, zorder=1)
    else:
        ax.scatter(eps, sub["agreed_price"], color=color, s=70, zorder=4,
                   label="Agreed price", edgecolors="white", linewidth=0.8)
        for _, row in sub.iterrows():
            ax.fill_between([row["episode_index"] - 0.35, row["episode_index"] + 0.35],
                            row["cost"], row["valuation"], alpha=0.07, color=color, zorder=1)

    ax.set_title(f"{label}  (avg error from Nash = {summary[label.lower()]['mean_price_error_from_nash']:.1f})",
                 fontsize=12)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Price")
    ax.set_xlim(0.3, 10.7)
    ax.set_xticks(range(1, 11))
    ax.legend(fontsize=9)

# Add shading explanation as a note
axes[0].text(0.02, 0.02, "Shaded band = ZOPA [cost, valuation]",
             transform=axes[0].transAxes, fontsize=8, color="#666666", va="bottom")

plt.tight_layout()
fig.savefig(OUT_DIR / "fig2_price_vs_nash.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig2_price_vs_nash.png")


# ── Figure 3: Rounds to agreement + memo anchor trace ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Memory Accelerates Convergence — But Anchoring Creates Risk", fontsize=14, y=1.01)

# Left: rounds to agreement
ax = axes[0]
eps_m = mem["episode_index"]
eps_ml = mls["episode_index"]
ax.bar(eps_m - 0.2, mem["agreement_turn"], width=0.38, color=MEMORY_COLOR, label="Memory", zorder=3)
ax.bar(eps_ml + 0.2, mls["agreement_turn"], width=0.38, color=MEMLESS_COLOR, label="Memoryless", zorder=3)
ax.axhline(summary["memory"]["mean_rounds_to_agreement"], color=MEMORY_COLOR, linewidth=1.5,
           linestyle="--", alpha=0.6, label=f"Memory avg ({summary['memory']['mean_rounds_to_agreement']:.1f})")
ax.axhline(summary["memoryless"]["mean_rounds_to_agreement"], color=MEMLESS_COLOR, linewidth=1.5,
           linestyle=":", alpha=0.6, label=f"Memoryless avg ({summary['memoryless']['mean_rounds_to_agreement']:.1f})")
ax.set_title("Rounds to Agreement per Episode")
ax.set_xlabel("Episode")
ax.set_ylabel("Rounds")
ax.set_xticks(range(1, 11))
ax.set_ylim(0, 11)
ax.legend(fontsize=9)

# Right: buyer's opening offer over memory episodes (illustrates anchoring)
ax2 = axes[1]
opening_offers = []
for _, row in mem.iterrows():
    conv = json.loads(row["conversation_json"])
    first_offer = next((t["price"] for t in conv if t["speaker"] == "buyer" and t["action"] == "offer"), None)
    opening_offers.append(first_offer)

mem["buyer_opening"] = opening_offers
mem["nash_price_ep"] = mem["nash_price"]

ax2.plot(mem["episode_index"], mem["nash_price_ep"], color=NASH_COLOR, linewidth=1.5,
         linestyle="--", label="Nash price", zorder=2)
ax2.plot(mem["episode_index"], mem["buyer_opening"], color=MEMORY_COLOR, linewidth=2,
         marker="o", markersize=6, label="Buyer's opening offer", zorder=4)

# Mark ZOPA violation episodes
zopa_bad = mem[~mem["zopa_ok"]]
ax2.scatter(zopa_bad["episode_index"], zopa_bad["buyer_opening"],
            color=ZOPA_VIOLATION_COLOR, s=120, marker="X", zorder=5,
            label="Episode → ZOPA violation")

ax2.set_title("Memory Agent's Opening Offer vs Nash (Buyer-Memory Condition)")
ax2.set_xlabel("Episode")
ax2.set_ylabel("Price")
ax2.set_xticks(range(1, 11))
ax2.legend(fontsize=9)

# Annotate the anchoring plateau
ax2.annotate("Buyer anchors on ~43\nregardless of Nash", xy=(6, 43),
             xytext=(3.5, 20), fontsize=8.5, color=ZOPA_VIOLATION_COLOR,
             arrowprops=dict(arrowstyle="->", color=ZOPA_VIOLATION_COLOR, lw=1.2))

plt.tight_layout()
fig.savefig(OUT_DIR / "fig3_convergence_and_anchoring.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig3_convergence_and_anchoring.png")

print(f"\nAll figures written to {OUT_DIR.resolve()}/")
