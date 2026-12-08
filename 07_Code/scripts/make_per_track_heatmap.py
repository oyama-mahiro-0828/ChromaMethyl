from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody")
SRC = ROOT / "analysis/figures_main_20261105/data/fair_final300k_per_track.csv"
OUT = ROOT / "analysis/improvements_20261113"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(SRC).sort_values("Spearman_M3", ascending=False).reset_index(drop=True)
df["label"] = df.display_name.str.replace("-", " ", regex=False).str.replace("_", " ", regex=False)
cols = ["Spearman_M0", "Spearman_M3", "Spearman_M3_minus_M0"]
mat = df[cols].to_numpy(float)
fig, ax = plt.subplots(figsize=(7.4, 10.2))
im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-0.10, vmax=0.10)
# Separate color scaling for the first two columns by drawing overlays is avoided;
# instead use a two-panel layout.
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(8.2, 10.0), gridspec_kw={"width_ratios": [1, 1, 1.1]})
for ax, col, title, vmin, vmax, cmap in [
    (axes[0], "Spearman_M0", "M0 Spearman", 0.2, 0.9, "viridis"),
    (axes[1], "Spearman_M3", "M3 Spearman", 0.2, 0.9, "viridis"),
    (axes[2], "Spearman_M3_minus_M0", "M3 − M0", -0.02, 0.12, "RdBu_r"),
]:
    v = df[col].to_numpy(float)[:, None]
    im = ax.imshow(v, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10, pad=6)
    ax.set_xticks([])
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.label if ax is axes[0] else [], fontsize=7)
    for i, x in enumerate(v[:, 0]):
        ax.text(0, i, f"{x:.3f}", ha="center", va="center", fontsize=6,
                color="white" if col != "Spearman_M3_minus_M0" and (x - vmin) / (vmax - vmin) < 0.35 else "black")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
fig.subplots_adjust(left=0.28, right=0.96, top=0.96, bottom=0.03, wspace=0.35)
fig.savefig(OUT / "per_track_heatmap.png", dpi=300)
fig.savefig(OUT / "per_track_heatmap.pdf")
plt.close(fig)
df.to_csv(OUT / "per_track_table.csv", index=False)
print(df[["display_name", "Spearman_M0", "Spearman_M3", "Spearman_M3_minus_M0"]].to_string(index=False))
