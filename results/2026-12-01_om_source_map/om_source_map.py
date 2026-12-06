"""How different are the prompts of each source in one-million-instructions?

1. Text of a prompt = system + "\n" + user when there is a system field (alpaca and dolly
   keep the instruction there), else user. self_instruct and super_natural_instructions are
   row-for-row identical copies in this dataset, so they are merged.
2. Every unique prompt of every source is embedded with all-MiniLM-L6-v2 (unit-norm).
   Exact mean pairwise cosine within each source and between each pair of sources follows
   from the source centroids (mean of a.b over pairs = mu_A . mu_B).
3. A balanced sample (N_PER_SOURCE unique prompts per source) is used for the 15-NN
   same-source rate, the silhouette, a linear probe, and the UMAP picture.

Environment variables: PARQUET (local file; downloaded from the Hub if unset), OUT,
N_PER_SOURCE (10000), EMBED_ALL (1), MAX_PER_SOURCE_ALL (0 = no cap, for smoke tests).
"""
import faulthandler
import json
import os
import time

faulthandler.enable()  # print a traceback if the process dies in native code

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, silhouette_samples
from sklearn.model_selection import train_test_split

OUT = os.environ.get("OUT", "/kaggle/working/om_source_map")
N_PER_SOURCE = int(os.environ.get("N_PER_SOURCE", 10000))
EMBED_ALL = os.environ.get("EMBED_ALL", "1") == "1"
MAX_ALL = int(os.environ.get("MAX_PER_SOURCE_ALL", 0))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a):
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"[{time.time() - t0:6.0f}s | peak RSS {rss:4.1f} GB]", *a, flush=True)

# ---------------------------------------------------------------- data
parquet = os.environ.get("PARQUET")
if not parquet:
    from huggingface_hub import hf_hub_download
    parquet = hf_hub_download("wentingzhao/one-million-instructions",
                              "data/train-00000-of-00001-5ff8dfb8509b4694.parquet",
                              repo_type="dataset")
df = pd.read_parquet(parquet)
users = [(u or "").strip() for u in df.user.tolist()]
systems = [(s or "").strip() for s in df.system.tolist()]
sources = df.source.tolist()
del df
SAME = "self_instruct = super_nat_instr"
by_source = {}  # source -> list of texts (all rows)
for u, s, src in zip(users, systems, sources):
    if src == "super_natural_instructions":
        continue  # identical copy of self_instruct
    if src == "self_instruct":
        src = SAME
    text = (s + "\n" + u).strip() if s else u
    if text:
        by_source.setdefault(src, []).append(text)
del users, systems, sources

rng = np.random.default_rng(0)
stats, unique, sample_parts = {}, {}, []
for src, texts in sorted(by_source.items()):
    uniq = list(dict.fromkeys(texts))  # keeps first occurrence order
    words = np.array([len(t.split()) for t in uniq])
    stats[src] = {"rows": len(texts), "unique": len(uniq),
                  "duplicate_rate": round(1 - len(uniq) / len(texts), 4),
                  "words_median": float(np.median(words)), "words_p90": float(np.percentile(words, 90))}
    order = rng.permutation(len(uniq))
    unique[src] = [uniq[i] for i in order[:MAX_ALL]] if MAX_ALL else uniq
    pick = order[:N_PER_SOURCE]
    sample_parts.append(pd.DataFrame({"source": src, "text": [uniq[i] for i in pick]}))
sample = pd.concat(sample_parts, ignore_index=True)
del by_source
log(json.dumps(stats, indent=1))
log("balanced sample:", sample.source.value_counts().to_dict())

# ---------------------------------------------------------------- embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
model.max_seq_length = 128
if DEVICE == "cuda":
    model.half()
def embed(texts):
    return model.encode(texts, batch_size=512 if DEVICE == "cuda" else 64, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

emb = embed(sample.text.tolist())
log("embedded balanced sample", emb.shape)

names = sorted(stats)
if EMBED_ALL:
    # exact centroids over every unique prompt; keep only sums, not the vectors
    sums, counts = {}, {}
    for src in names:
        texts = unique[src]
        acc = np.zeros(emb.shape[1], dtype=np.float64)
        for i in range(0, len(texts), 200_000):
            acc += embed(texts[i:i + 200_000]).astype(np.float64).sum(0)
        sums[src], counts[src] = acc, len(texts)
        log(f"embedded all {len(texts):,} unique prompts of {src}")
else:
    sums = {s: emb[sample.source.values == s].astype(np.float64).sum(0) for s in names}
    counts = {s: int((sample.source.values == s).sum()) for s in names}
del unique

def cos_matrix(sums, counts):
    mu = {s: sums[s] / counts[s] for s in names}
    M = np.zeros((len(names), len(names)))
    for a, sa in enumerate(names):
        for b, sb in enumerate(names):
            if a == b:
                n = counts[sa]
                M[a, b] = (n * n * mu[sa] @ mu[sa] - n) / (n * (n - 1))  # excludes self-pairs
            else:
                M[a, b] = mu[sa] @ mu[sb]
    return M
S_all = cos_matrix(sums, counts)
order_names = [names[i] for i in np.argsort(-np.diag(S_all))]  # most homogeneous first
perm = [names.index(s) for s in order_names]
S_all = S_all[np.ix_(perm, perm)]
names = order_names
all_n = sum(counts.values())
mu_all = sum(sums.values()) / all_n
log("cosine matrix done; dataset-wide mean pairwise cosine", float(mu_all @ mu_all))
# save what took the GPU time, then free the GPU before the CPU-only steps
np.save(f"{OUT}/sample_emb.npy", emb)
sample.to_parquet(f"{OUT}/sample.parquet")
pd.DataFrame(S_all, index=names, columns=names).round(4).to_csv(f"{OUT}/cosine_matrix.csv")
json.dump({"counts": counts, "sums": {s: v.tolist() for s, v in sums.items()}, "stats": stats},
          open(f"{OUT}/centroid_sums.json", "w"))
del model
if DEVICE == "cuda":
    torch.cuda.empty_cache()
log("intermediate files saved")

# ---------------------------------------------------------------- balanced-sample metrics
src = np.array(sample.source.tolist(), dtype=object)
idx = {s: np.where(src == s)[0] for s in names}
K = 15
same = np.zeros(len(emb))
nn_src_counts = np.zeros((len(names), len(names)))  # where do the 15 neighbours come from
code = np.array([names.index(s) for s in src])
CH = 512  # CPU, small chunks: 512 x 90k sims + indices < 0.6 GB
for start in range(0, len(emb), CH):
    sims = emb[start:start + CH] @ emb.T
    rows = np.arange(sims.shape[0])
    sims[rows, start + rows] = -2  # drop self
    nn = np.argpartition(-sims, K, axis=1)[:, :K]
    del sims
    c = code[nn]
    same[start:start + CH] = (c == code[start:start + CH, None]).mean(1)
    for row_code, nbrs in zip(code[start:start + CH], c):
        np.add.at(nn_src_counts[row_code], nbrs, 1)
    if start % (CH * 40) == 0:
        log(f"15-NN {start:,}/{len(emb):,}")
nn_mix = nn_src_counts / nn_src_counts.sum(1, keepdims=True)
log("15-NN done")

sub = np.concatenate([rng.choice(i, min(2000, len(i)), replace=False) for i in idx.values()])
sil = silhouette_samples(emb[sub], src[sub], metric="cosine")
log("silhouette done")

Xtr, Xte, ytr, yte = train_test_split(emb, src, test_size=0.25, random_state=0, stratify=src)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
pred = clf.predict(Xte)
acc = float((pred == yte).mean())
CM = confusion_matrix(yte, pred, labels=names, normalize="true")
log("linear probe accuracy", acc)

table = pd.DataFrame({
    "source": names,
    "rows": [stats[s]["rows"] for s in names],
    "unique": [stats[s]["unique"] for s in names],
    "duplicate_rate": [stats[s]["duplicate_rate"] for s in names],
    "words_median": [stats[s]["words_median"] for s in names],
    "embedded_for_cosine": [counts[s] for s in names],
    "intra_cos": np.diag(S_all),
    "mean_inter_cos": [np.mean([S_all[i, j] for j in range(len(names)) if j != i]) for i in range(len(names))],
    "closest_other_source": [names[max((j for j in range(len(names)) if j != i), key=lambda j: S_all[i, j])] for i in range(len(names))],
    "knn15_same_source": [same[idx[s]].mean() for s in names],
    "silhouette": [sil[src[sub] == s].mean() for s in names],
    "probe_recall": [CM[i, i] for i in range(len(names))],
})
table.round(4).to_csv(f"{OUT}/source_metrics.csv", index=False)
pd.DataFrame(S_all, index=names, columns=names).round(4).to_csv(f"{OUT}/cosine_matrix.csv")
pd.DataFrame(CM, index=names, columns=names).round(4).to_csv(f"{OUT}/probe_confusion.csv")
pd.DataFrame(nn_mix, index=names, columns=names).round(4).to_csv(f"{OUT}/knn15_neighbour_sources.csv")
summary = {"rows_total": int(sum(stats[s]["rows"] for s in names)), "unique_embedded_for_cosine": int(all_n),
           "embed_all": EMBED_ALL, "n_per_source_sample": N_PER_SOURCE, "n_sample": int(len(emb)),
           "n_sources": len(names), "encoder": "sentence-transformers/all-MiniLM-L6-v2 (max 128 tokens)",
           "dataset_mean_pairwise_cos": float(mu_all @ mu_all),
           "knn_k": K, "knn_chance": float(np.mean([len(i) / len(emb) for i in idx.values()])),
           "knn15_same_source_overall": float(same.mean()), "silhouette_overall": float(sil.mean()),
           "probe_accuracy": acc, "probe_chance": float(max(len(i) for i in idx.values()) / len(emb)),
           "source_stats": stats}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
ex = {s: sample.text[idx[s][:8]].str.slice(0, 300).tolist() for s in names}
json.dump(ex, open(f"{OUT}/examples.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(table.round(3).to_string(index=False))
print(json.dumps({k: v for k, v in summary.items() if k != "source_stats"}, indent=1), flush=True)

# ---------------------------------------------------------------- UMAP picture
xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(emb)
np.save(f"{OUT}/umap2d.npy", xy.astype(np.float32))
sample.assign(x=xy[:, 0], y=xy[:, 1]).to_parquet(f"{OUT}/sample_umap.parquet")
log("umap done")

INK, INK2, GRID, BLUE, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#cfcfcf"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
short = {s: s.replace(SAME, "self_instruct = super_nat.") for s in names}
tab = table.set_index("source")

ncol = 3
nrow = int(np.ceil(len(names) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 5 * nrow), dpi=110)
bg = rng.permutation(len(xy))
for ax in axes.flat[len(names):]:
    ax.axis("off")
for ax, s in zip(axes.flat, names):
    ax.scatter(xy[bg, 0], xy[bg, 1], s=0.6, c=GRAY, alpha=0.35, linewidths=0, rasterized=True)
    i = idx[s]
    ax.scatter(xy[i, 0], xy[i, 1], s=1.6, c=BLUE, alpha=0.55, linewidths=0, rasterized=True)
    r = tab.loc[s]
    ax.set_title(short[s], fontsize=13, loc="left", fontweight="bold")
    ax.text(0.01, 0.01, f"within-source cos {r['intra_cos']:.2f} · same-source 15-NN {100 * r['knn15_same_source']:.0f}%\n"
            f"{int(r['rows']):,} rows · {int(r['unique']):,} unique", transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
fig.suptitle("one-million-instructions: each source (blue) against all other sources (gray)\n"
             f"UMAP of all-MiniLM-L6-v2 embeddings · {len(xy):,} prompts, {N_PER_SOURCE:,} unique per source",
             fontsize=15, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/umap_by_source.png")
plt.close(fig)

def heat(M, title, fname, vmin, vmax, cbar):
    fig, ax = plt.subplots(figsize=(10.5, 9), dpi=110)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f5f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    lab = [short[s] for s in names]
    ax.set_xticks(range(len(names)), lab, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(len(names)), lab, fontsize=10)
    for a in range(len(names)):
        for b in range(len(names)):
            v = M[a, b]
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if (v - vmin) / (vmax - vmin) > 0.55 else INK,
                    fontweight="bold" if a == b else "normal")
    ax.set_title(title, fontsize=13, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    c = fig.colorbar(im, ax=ax, fraction=0.04)
    c.set_label(cbar)
    c.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}")
    plt.close(fig)

heat(S_all, "Mean cosine similarity between prompts, over every unique prompt\n"
     "(diagonal = within one source, off-diagonal = between two sources)",
     "cosine_matrix.png", 0, float(S_all.max()) * 1.1, "mean pairwise cosine similarity")
heat(nn_mix, "Where do a prompt's 15 nearest neighbours come from?\n"
     f"rows = the prompt's source, columns = the neighbours' source (balanced sample, chance = {1 / len(names):.2f})",
     "knn15_neighbour_sources.png", 0, 1, "fraction of the 15 neighbours")
heat(CM, f"Linear probe on the embedding: true source (rows) vs predicted (columns)\n"
     f"accuracy {100 * acc:.1f}% on a held-out 25% (chance ≈ {100 * summary['probe_chance']:.0f}%)",
     "probe_confusion.png", 0, 1, "fraction of the row")
log("done")
