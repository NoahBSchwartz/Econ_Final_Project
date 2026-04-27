"""Schematic of the experimental setup for a paper figure."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.set_xlim(0, 100); ax.set_ylim(-4, 50)
ax.axis("off")

def box(x, y, w, h, text, fc="white", ec="black", lw=1.4, fs=13, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=0.8",
                       fc=fc, ec=ec, lw=lw)
    ax.add_patch(p)
    weight = "bold" if bold else "normal"
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight)

def arrow(x1, y1, x2, y2, lw=1.6, rad=0):
    style = f"arc3,rad={rad}" if rad else "arc3"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 connectionstyle=style, arrowstyle="-|>",
                 mutation_scale=18, lw=lw, color="black"))

# Top row: data → activations → splits
box( 2, 33, 18, 12, "TriviaQA\n15,228 Qs")
box(26, 33, 22, 12, "Hidden states\nLlama / Qwen")
box(54, 33, 14, 12, "Train\n12,181", fc="#e6f0fa")
box(70, 33, 12, 12, "Dev\n1,521",   fc="#e6f0fa")
box(84, 33, 14, 12, "Test\n1,526",  fc="#fde0d0")

arrow(20, 39, 26, 39)
arrow(48, 39, 54, 39)

# Loop block (single rounded box wrapping three steps)
box(8, 4, 70, 18, "", ec="black", lw=1.2, fc="#f7f7f7")
ax.text(13, 19, "Search loop", fontsize=13, fontweight="bold")

box(12, 8, 18, 9, "Edit\nprobe")
box(34, 8, 18, 9, "Fit on train\nscore on dev")
box(56, 8, 18, 9, "Keep / revert\non dev AUC")
arrow(30, 12.5, 34, 12.5)
arrow(52, 12.5, 56, 12.5)
# loopback
ax.add_patch(FancyArrowPatch((65, 8), (21, 8),
             connectionstyle="arc3,rad=-0.4", arrowstyle="-|>",
             mutation_scale=18, lw=1.6, color="black"))

# Train+Dev feed loop
arrow(61, 33, 35, 22, rad=-0.15)
arrow(76, 33, 50, 22, rad=-0.10)

# Final eval box
box(82, 4, 16, 18, "Refit on\ntrain+dev\n→ Test", fc="#fde0d0")
arrow(78, 13, 82, 13)
arrow(91, 22, 91, 33)

fig.tight_layout()
fig.savefig("setup.png", dpi=180, bbox_inches="tight")
print("saved setup.png")
