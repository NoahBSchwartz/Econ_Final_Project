#!/usr/bin/env python3
"""Compact academic setting diagram — suitable as a small paper figure."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path("comparison_figures")
OUT_DIR.mkdir(exist_ok=True)

BUYER_C  = "#0B6E4F"
SELLER_C = "#C84C09"
MEMO_C   = "#2C5F8A"
FLOW_C   = "#444444"

plt.rcParams.update({"font.family": "serif"})

fig, ax = plt.subplots(figsize=(7, 4.0))
ax.set_xlim(0, 7)
ax.set_ylim(0, 4.0)
ax.axis("off")

def box(x, y, w, h, text, fc="white", ec="#999", tc="black", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal",
            linespacing=1.5, zorder=4)

def arrow(x1, y1, x2, y2, color=FLOW_C, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                mutation_scale=12,
                                connectionstyle=f"arc3,rad={rad}"))

def txt(x, y, s, fs=9, color="#555", ha="center", bold=False):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", zorder=4)

# ── Agent boxes ───────────────────────────────────────────────────────────────
box(0.1, 2.9, 1.9, 0.75,
    "Buyer\nv ~ U[50, 100]",
    fc="#EBF5F0", ec=BUYER_C, tc=BUYER_C, fs=10, bold=True)

box(5.0, 2.9, 1.9, 0.75,
    "Seller\nc ~ U[0, 60]",
    fc="#FBF0EB", ec=SELLER_C, tc=SELLER_C, fs=10, bold=True)

# ── Negotiation box ───────────────────────────────────────────────────────────
box(2.35, 2.6, 2.3, 1.05,
    "Negotiation\n≤ 10 rounds",
    fc="white", ec="#888", fs=10)

# agents → negotiation arrows
arrow(2.0, 3.28, 2.35, 3.28, color=BUYER_C)
arrow(5.0, 3.28, 4.65, 3.28, color=SELLER_C)

# ── Outcome box ───────────────────────────────────────────────────────────────
box(2.6, 1.55, 1.8, 0.65,
    "Price  p*\nor  No deal",
    fc="white", ec="#888", fs=10)

arrow(3.5, 2.6, 3.5, 2.2, color=FLOW_C)

# ── Memo update box ───────────────────────────────────────────────────────────
box(2.35, 0.52, 2.3, 0.65,
    "Memo Update",
    fc="#EEF3F8", ec=MEMO_C, tc=MEMO_C, fs=10, bold=True)

arrow(3.5, 1.55, 3.5, 1.17, color=MEMO_C)

# loop-back arrows → next episode
ax.annotate("", xy=(0.2, 2.9), xytext=(2.35, 0.84),
            arrowprops=dict(arrowstyle="-|>", color=MEMO_C, lw=1.3,
                            mutation_scale=10,
                            connectionstyle="arc3,rad=-0.35"), zorder=5)
ax.annotate("", xy=(6.8, 2.9), xytext=(4.65, 0.84),
            arrowprops=dict(arrowstyle="-|>", color=MEMO_C, lw=1.3,
                            mutation_scale=10,
                            connectionstyle="arc3,rad=0.35"), zorder=5)

txt(0.75, 1.85, "next\nepisode", fs=8.5, color=MEMO_C)
txt(6.25, 1.85, "next\nepisode", fs=8.5, color=MEMO_C)

# ── Conditions legend ─────────────────────────────────────────────────────────
ax.plot([0.1, 6.9], [0.38, 0.38], color="#ccc", lw=0.8)

conditions = [
    (BUYER_C,   "Buyer memory"),
    (SELLER_C,  "Seller memory"),
    ("#888888", "No memory"),
]
for i, (color, label) in enumerate(conditions):
    cx = 0.9 + i * 2.2
    ax.plot(cx, 0.19, "s", color=color, markersize=7, zorder=4)
    txt(cx + 0.18, 0.19, label, fs=9, color=color, ha="left", bold=True)

plt.tight_layout(pad=0.3)
fig.savefig(OUT_DIR / "fig_setting_diagram.png", dpi=220,
            bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_setting_diagram.png")
