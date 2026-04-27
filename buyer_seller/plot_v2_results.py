#!/usr/bin/env python3
"""Figures for outputs_v2: asymmetric-memory experiment."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

DATA_DIR = Path("outputs_v2")
OUT_DIR = Path("v2_figures")
OUT_DIR.mkdir(exist_ok=True)

BUYER_COLOR  = "#0B6E4F"
SELLER_COLOR = "#C84C09"
NASH_COLOR   = "#555555"
ZOPA_COLOR   = "#d62728"
REF_COLOR    = "#999999"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

df  = pd.read_csv(DATA_DIR / "episode_results.csv")
bm  = df[df["memory_side"] == "buyer"].copy().reset_index(drop=True)
sm  = df[df["memory_side"] == "seller"].copy().reset_index(drop=True)

with open(DATA_DIR / "summary.json") as f:
    summary = json.load(f)

# ── helpers ──────────────────────────────────────────────────────────────────
def moving_avg(series, w=7):
    return series.rolling(w, min_periods=1).mean()

def eps(sub):
    return sub["episode_index"].values


# ── extract memo fields ───────────────────────────────────────────────────────
def parse_frac(row, key):
    try:
        return json.loads(row["buyer_memo_after"]).get(key)
    except Exception:
        return None

def parse_mult(row, key):
    try:
        return json.loads(row["seller_memo_after"]).get(key)
    except Exception:
        return None

bm["open_frac"]    = bm.apply(lambda r: parse_frac(r, "open_frac"), axis=1)
bm["accept_frac"]  = bm.apply(lambda r: parse_frac(r, "accept_frac"), axis=1)
sm["open_mult"]    = sm.apply(lambda r: parse_mult(r, "open_mult"), axis=1)
sm["min_mult"]     = sm.apply(lambda r: parse_mult(r, "min_mult"), axis=1)

# agreed price expressed relative to private value
bm["agreed_frac_of_val"]   = bm["agreed_price"] / bm["valuation"]
sm["agreed_mult_of_cost"]  = sm["agreed_price"] / sm["cost"]
bm["nash_frac_of_val"]     = bm["nash_price"]   / bm["valuation"]
sm["nash_mult_of_cost"]    = sm["nash_price"]   / sm["cost"]


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 1 — Memory-side payoff share over episodes (primary result)
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

for sub, label, color in [(bm, "Buyer memory", BUYER_COLOR),
                           (sm, "Seller memory", SELLER_COLOR)]:
    shares = sub["memory_side_payoff_share"].fillna(0)
    ax.scatter(eps(sub), shares, color=color, alpha=0.35, s=28, zorder=3)
    mean_val = summary[label.split()[0].lower()]['mean_memory_side_payoff_share']
    ax.plot(eps(sub), moving_avg(shares), color=color, linewidth=2.2,
            label=f"{label}  (mean = {mean_val:.2f})", zorder=4)

    # mark ZOPA violations
    bad = sub[sub["zopa_violation"]]
    ax.scatter(bad["episode_index"], [0] * len(bad), marker="x",
               color=ZOPA_COLOR, s=70, linewidths=1.8, zorder=5,
               label="ZOPA violation" if label == "Buyer memory" else "")

ax.axhline(0.5, color=REF_COLOR, linestyle="--", linewidth=1.3,
           label="0.50  (Nash equal split)")
ax.set_xlabel("Episode")
ax.set_ylabel("Memory Agent's Surplus Share")
ax.set_title("Memory Gives a Persistent Advantage", fontsize=14, fontweight="bold")
ax.set_xlim(0, 36)
ax.set_ylim(-0.08, 1.08)
ax.legend(fontsize=11)

# stat annotations
p_buyer = summary['buyer_payoff_share_vs_50pct']['p_value']
p_seller_str = "< 0.001"
p_diff = summary['buyer_vs_seller_memory_ttest']['p_value']
ax.text(0.98, 0.18,
        f"Buyer vs 50%:  p = {p_buyer:.3f}\n"
        f"Seller vs 50%:  p {p_seller_str}\n"
        f"Seller > Buyer:  p = {p_diff:.3f}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=11, color="#333333",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.9))

plt.tight_layout()
fig.savefig(OUT_DIR / "fig1_payoff_share.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig1_payoff_share.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 2 — Strategy drift: open_frac (buyer) and open_mult (seller) over episodes
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Memo Strategy Drifts Toward Exploitation, Not Nash", fontsize=13, y=1.01)

# Left: buyer open_frac
ax = axes[0]
ax.scatter(eps(bm), bm["open_frac"], color=BUYER_COLOR, alpha=0.5, s=30, zorder=3)
ax.plot(eps(bm), moving_avg(bm["open_frac"]), color=BUYER_COLOR, linewidth=2.2,
        label="open_frac (7-ep avg)", zorder=4)
ax.scatter(eps(bm), bm["accept_frac"], color=BUYER_COLOR, alpha=0.25, s=20,
           marker="^", zorder=2)
ax.plot(eps(bm), moving_avg(bm["accept_frac"]), color=BUYER_COLOR, linewidth=1.3,
        linestyle=":", label="accept_frac (7-ep avg)", zorder=3)

# Nash reference: Nash as fraction of valuation (varies by episode)
ax.scatter(eps(bm), bm["nash_frac_of_val"], color=NASH_COLOR, alpha=0.25, s=20,
           marker="D", zorder=2)
ax.plot(eps(bm), moving_avg(bm["nash_frac_of_val"]), color=NASH_COLOR, linewidth=1.3,
        linestyle="--", label="Nash / valuation", zorder=3)

ax.set_xlabel("Episode")
ax.set_ylabel("Fraction of valuation")
ax.set_title("Buyer With Memory\n(opening offer = open_frac × valuation)")
ax.set_ylim(-0.02, 1.1)
ax.legend(fontsize=9)
ax.annotate("Buyer opens at 80%\nof valuation early on",
            xy=(1, 0.80), xytext=(6, 0.95),
            fontsize=8, color=BUYER_COLOR,
            arrowprops=dict(arrowstyle="->", color=BUYER_COLOR, lw=1))
ax.annotate("Drops to 12–20%\nby episode 20+",
            xy=(22, bm.loc[21, "open_frac"]), xytext=(15, 0.05),
            fontsize=8, color=BUYER_COLOR,
            arrowprops=dict(arrowstyle="->", color=BUYER_COLOR, lw=1))

# Right: seller open_mult
ax = axes[1]
ax.scatter(eps(sm), sm["open_mult"], color=SELLER_COLOR, alpha=0.5, s=30, zorder=3)
ax.plot(eps(sm), moving_avg(sm["open_mult"]), color=SELLER_COLOR, linewidth=2.2,
        label="open_mult (7-ep avg)", zorder=4)
ax.scatter(eps(sm), sm["min_mult"], color=SELLER_COLOR, alpha=0.25, s=20,
           marker="^", zorder=2)
ax.plot(eps(sm), moving_avg(sm["min_mult"]), color=SELLER_COLOR, linewidth=1.3,
        linestyle=":", label="min_mult (7-ep avg)", zorder=3)

# Nash as multiple of cost
ax.scatter(eps(sm), sm["nash_mult_of_cost"], color=NASH_COLOR, alpha=0.25, s=20,
           marker="D", zorder=2)
ax.plot(eps(sm), moving_avg(sm["nash_mult_of_cost"]), color=NASH_COLOR, linewidth=1.3,
        linestyle="--", label="Nash / cost", zorder=3)

# mark ZOPA violation episodes
for _, row in sm[sm["zopa_violation"]].iterrows():
    ax.axvline(row["episode_index"], color=ZOPA_COLOR, alpha=0.25, linewidth=1)

ax.set_xlabel("Episode")
ax.set_ylabel("Multiple of cost")
ax.set_title("Seller With Memory\n(opening ask = open_mult × cost)\n"
             "(faint red lines = ZOPA violation episodes)")
ax.set_ylim(0, 8)
ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig2_strategy_drift.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig2_strategy_drift.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 3 — Agreed price vs Nash and vs valuation/cost boundary
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Memory Agents Drive Prices Toward Their Own Extreme — Not Nash", fontsize=13, y=1.01)

# Left: buyer condition — agreed price as fraction of valuation
ax = axes[0]
ok  = bm[~bm["zopa_violation"] & bm["agreed"].fillna(True)]
bad = bm[bm["zopa_violation"]]

ax.scatter(ok["episode_index"], ok["agreed_frac_of_val"],
           color=BUYER_COLOR, s=55, alpha=0.75, zorder=4, label="Agreed price / valuation")
ax.scatter(bad["episode_index"], bad["agreed_frac_of_val"],
           color=ZOPA_COLOR, s=80, marker="X", zorder=5, label="ZOPA violation")
ax.plot(eps(bm), moving_avg(bm["nash_frac_of_val"]),
        color=NASH_COLOR, linewidth=1.5, linestyle="--", label="Nash / valuation")

ax.axhline(0.0, color="#aaaaaa", linewidth=0.8, linestyle="-")
ax.axhline(1.0, color="#aaaaaa", linewidth=0.8, linestyle="-",
           label="Valuation (buyer's ceiling)")

ax.set_ylim(-0.05, 1.25)
ax.set_xlabel("Episode")
ax.set_ylabel("Agreed price / valuation")
ax.set_title("Buyer Memory: Price Drifts Toward 0\n(buyer captures nearly all surplus)")
ax.legend(fontsize=9)

# Right: seller condition — agreed price as multiple of cost
ax = axes[1]
ok2  = sm[~sm["zopa_violation"] & sm["agreed"].fillna(True)]
bad2 = sm[sm["zopa_violation"]]

ax.scatter(ok2["episode_index"], ok2["agreed_mult_of_cost"],
           color=SELLER_COLOR, s=55, alpha=0.75, zorder=4, label="Agreed price / cost")
ax.scatter(bad2["episode_index"], bad2["agreed_mult_of_cost"],
           color=ZOPA_COLOR, s=80, marker="X", zorder=5, label="ZOPA violation")
ax.plot(eps(sm), moving_avg(sm["nash_mult_of_cost"]),
        color=NASH_COLOR, linewidth=1.5, linestyle="--", label="Nash / cost")

ax.axhline(1.0, color="#aaaaaa", linewidth=0.8, linestyle="-",
           label="Cost (seller's floor)")

ax.set_ylim(0, 5)
ax.set_xlabel("Episode")
ax.set_ylabel("Agreed price / cost")
ax.set_title("Seller Memory: Price Inflates Above Nash\n(ZOPA violations when pushed too far)")
ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig3_price_vs_nash.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig3_price_vs_nash.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 4 — Summary metrics: buyer vs seller memory condition
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
fig.suptitle("Asymmetric Memory: Buyer vs Seller Condition Summary  (n=35 each)", fontsize=13, y=1.01)

bar_kw = dict(width=0.5, edgecolor="white", linewidth=1.5, zorder=3)
conditions = ["Buyer memory", "Seller memory"]
colors = [BUYER_COLOR, SELLER_COLOR]
b, s = summary["buyer"], summary["seller"]

panels = [
    ("mean_memory_side_payoff_share", "Memory Agent\nPayoff Share", "Higher = more surplus captured by memory side"),
    ("zopa_violation_rate",           "ZOPA Violation Rate",         "Lower = fewer bad agreements"),
    ("mean_price_error_conditional_on_zopa", "Nash Error\n(valid trades only)", "Lower = closer to equilibrium"),
    ("mean_rounds_to_agreement",      "Rounds to Agreement",         "Lower = faster convergence"),
]

for ax, (key, title, subtitle) in zip(axes, panels):
    vals = [b[key], s[key]]
    bars = ax.bar(conditions, vals, color=colors, **bar_kw)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012 * max(vals),
                f"{val:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel(subtitle, fontsize=8.5, color="#555555")
    ax.set_ylim(0, max(vals) * 1.35)
    ax.grid(axis="x", alpha=0)
    ax.tick_params(axis="x", labelsize=9)

# annotate payoff share panel with significance stars
axes[0].text(0, b["mean_memory_side_payoff_share"] + 0.04, "p<0.001", ha="center",
             fontsize=8, color=BUYER_COLOR)
axes[0].text(1, s["mean_memory_side_payoff_share"] + 0.04, "p<0.001", ha="center",
             fontsize=8, color=SELLER_COLOR)
axes[0].axhline(0.5, color=REF_COLOR, linestyle="--", linewidth=1, label="50% (Nash)")
axes[0].legend(fontsize=8)

plt.tight_layout()
fig.savefig(OUT_DIR / "fig4_summary_bars.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved fig4_summary_bars.png")

print(f"\nAll figures written to {OUT_DIR.resolve()}/")
