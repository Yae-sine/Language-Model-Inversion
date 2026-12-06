"""Redraw the three heatmaps from the CSVs (shorter titles, nothing cut off). usage: heatmaps.py <dir>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = sys.argv[1]
s = json.load(open(f"{d}/summary.json"))
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": INK2, "ytick.color": INK2})
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f5f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])


def heat(csv, title, subtitle, png, vmax, cbar):
    M = pd.read_csv(f"{d}/{csv}", index_col=0)
    lab = [c.replace("self_instruct = super_nat_instr", "self_instruct = super_nat.") for c in M.columns]
    fig, ax = plt.subplots(figsize=(10.5, 9.2), dpi=110)
    im = ax.imshow(M.values, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(lab)), lab, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(len(lab)), lab, fontsize=10)
    for a in range(len(lab)):
        for b in range(len(lab)):
            v = M.values[a, b]
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if v / vmax > 0.55 else INK, fontweight="bold" if a == b else "normal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    c = fig.colorbar(im, ax=ax, fraction=0.04)
    c.set_label(cbar, color=INK2)
    c.outline.set_visible(False)
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.94, subtitle, fontsize=10.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(f"{d}/{png}")
    plt.close(fig)


heat("cosine_matrix.csv", "Mean cosine similarity between prompts",
     f"diagonal = within one source, off-diagonal = between two sources · "
     f"all {s['unique_embedded_for_cosine']:,} unique prompts · whole-dataset mean {s['dataset_mean_pairwise_cos']:.3f}",
     "cosine_matrix.png", 0.18, "mean pairwise cosine similarity")
heat("knn15_neighbour_sources.csv", "Where do a prompt's 15 nearest neighbours come from?",
     f"rows = the prompt's source, columns = the neighbours' source · 10,000 prompts per source · "
     f"chance = {s['knn_chance']:.2f}", "knn15_neighbour_sources.png", 1, "fraction of the 15 neighbours")
heat("probe_confusion.csv", "Can a linear classifier tell the source from the embedding?",
     f"rows = true source, columns = predicted · accuracy {100 * s['probe_accuracy']:.1f}% on a held-out 25% · "
     f"chance = {100 * s['probe_chance']:.0f}%", "probe_confusion.png", 1, "fraction of the row")
print("ok")
