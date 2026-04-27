"""Plot dev AUC progression across all experiments (paper figure)."""

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results.tsv", sep="\t")
df["iter"] = range(1, len(df) + 1)
best_so_far = df["dev_auc"].cummax()

plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

fig, ax = plt.subplots(figsize=(11, 6))

keeps    = df[df["status"] == "keep"]
discards = df[df["status"] == "discard"]

ax.scatter(discards["iter"], discards["dev_auc"],
           c="#9a9a9a", s=55, alpha=0.9, label="discard", zorder=2)
ax.scatter(keeps["iter"], keeps["dev_auc"],
           c="#b2182b", s=120, label="keep", zorder=4,
           edgecolors="white", linewidths=1.8)
ax.plot(df["iter"], best_so_far, color="#b2182b", lw=3, zorder=3,
        label="best so far")

ax.axhline(df.dev_auc.iloc[0], color="black", lw=1.2, ls="--", alpha=0.6)

ax.set_xlabel("experiment")
ax.set_ylabel("dev AUC")
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=True)

fig.tight_layout()
fig.savefig("progress.png", dpi=180)
print("saved progress.png")
