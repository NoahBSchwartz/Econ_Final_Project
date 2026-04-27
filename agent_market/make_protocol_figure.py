"""
Minimal protocol figure for paper — large text, few words.
"""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("outputs/protocol_full/analysis")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif"})

W, H = 12.0, 6.0
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H+0.2); ax.axis("off")

COL_A, LIGHT_A = "#4878d0", "#d6e4f7"
COL_B, LIGHT_B = "#ee854a", "#fde8d5"
COL_C, LIGHT_C = "#6acc65", "#d9f5d6"
GREY = "#e8e8e8"; DGREY = "#333333"

def box(x, y, w, h, fc, ec, text, fs=11, bold=False, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.15",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, zorder=4, linespacing=1.5)

def arr(x0, y0, x1, y1, col):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8,
                        mutation_scale=12, connectionstyle="arc3,rad=0"))

BW, GAP = 3.3, 0.45
X0 = (W - 3*BW - 2*GAP) / 2
XA, XB, XC = X0, X0+BW+GAP, X0+2*(BW+GAP)

# y positions
YHDR = 5.00
YP   = 4.00
YR1  = 3.00
YR2  = 2.17
YRD  = 1.55
YAGG = 0.30
BH   = 0.72
NBH  = 0.50

# ── Title ──
ax.text(W/2, 5.85, "Three Communication Conditions",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#111111")

# ── Headers ──
for x, label, col, light in [
    (XA, "A: Silent",         COL_A, LIGHT_A),
    (XB, "B: Estimate-first", COL_B, LIGHT_B),
    (XC, "C: Reason-first",   COL_C, LIGHT_C),
]:
    box(x, YHDR, BW, 0.50, light, col, label, fs=12, bold=True, tc=col)

# ── A ──
box(XA, YP, BW, BH, LIGHT_A, COL_A, "Private signal\n→ estimate + 90% CI", fs=11)
arr(XA+BW/2, YP, XA+BW/2, YAGG+BH, COL_A)
box(XA, YAGG, BW, BH, GREY, DGREY, "Aggregate\ngroup estimate  Ê", fs=11)

# ── B ──
box(XB, YP,  BW, BH, LIGHT_B, COL_B, "Private signal\n→ estimate + 90% CI", fs=11)
arr(XB+BW/2, YP, XB+BW/2, YR1+BH, COL_B)
box(XB, YR1, BW, BH, LIGHT_B, COL_B, "See all estimates & CIs\n→ update  (×4 rounds)", fs=11)
arr(XB+BW/2, YR1, XB+BW/2, YAGG+BH, COL_B)
box(XB, YAGG, BW, BH, GREY, DGREY, "Aggregate\ngroup estimate  Ê", fs=11)

# ── C ──
box(XC, YP,  BW, BH, LIGHT_C, COL_C, "Private signal → estimate\n(not shared)", fs=11)
arr(XC+BW/2, YP, XC+BW/2, YR1+BH, COL_C)
box(XC, YR1, BW, BH, LIGHT_C, COL_C, "Write reasoning chain\n(no numbers shared)", fs=11)
arr(XC+BW/2, YR1, XC+BW/2, YR2+BH, COL_C)
box(XC, YR2, BW, BH, LIGHT_C, COL_C, "Read reasoning board\n→ first estimate + CI", fs=11)
arr(XC+BW/2, YR2, XC+BW/2, YRD+NBH, COL_C)
box(XC, YRD, BW, NBH, LIGHT_C, COL_C, "Estimate board  (×2 rounds)", fs=11)
arr(XC+BW/2, YRD, XC+BW/2, YAGG+BH, COL_C)
box(XC, YAGG, BW, BH, GREY, DGREY, "Aggregate\ngroup estimate  Ê", fs=11)

plt.savefig(OUT / "protocol_diagram.pdf", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "protocol_diagram.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved → {OUT}/protocol_diagram.{{pdf,png}}")
