# How different are the sources of one-million-instructions?

Kaggle kernel `vec2text-1m-source-map` (version 2, one T4, 13 min). The script is `om_source_map.py`. `heatmaps.py` redraws the three heatmaps from the CSVs.

## Method
- **Text of a prompt:** `system + "\n" + user` when `system` is set, else `user`. `alpaca` and `dolly` store the instruction in `system`, and `user` holds only the optional input.
- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`, inputs truncated to 128 tokens, unit-norm vectors, cosine similarity.
- **All unique prompts:** all 2,007,391 unique prompts (2,254,070 non-empty rows) were embedded.
  - Within-source and between-source mean cosine similarities are exact (`cosine_matrix.*`). For unit vectors, the mean of a·b over all pairs equals the dot product of the two centroids.
- **Balanced sample of 10,000 unique prompts per source (90k points):**
  - the share of each prompt's 15 nearest neighbours that come from its own source (chance = 11%), in the 384-d space;
  - the silhouette score;
  - a logistic-regression probe (75/25 split);
  - the UMAP picture. UMAP is only for viewing: distances between far-apart regions of the map mean nothing, and all the numbers come from the 384-d space.

## Data-quality findings
- **`super_natural_instructions` is a row-for-row copy of `self_instruct`** (77,840 identical rows), so they are merged here.
  - In our 100k training selection, the 4,143 prompts labelled `super_natural_instructions` are these same texts. Deduplication kept the first label it saw.
- **`gpt4_teacher` is 81% duplicates:** 88,933 rows but only 17,083 unique prompts. The most common one ("Rewrite the following paragraph in a more formal tone.") appears 300 times.
- **`lamini` is 78% of the rows** (1.83M), with 9.4% duplicates.
- **Our selection rule left out every `alpaca` prompt.** It drops rows with a system prompt, and `alpaca` (51,280 prompts) keeps its instruction in `system`. `dolly` is dropped too, but on purpose.

## Results

| source | unique prompts | median words | within cos | mean cos to other sources | closest other source | same-source 15-NN | probe recall |
|---|---|---|---|---|---|---|---|
| gpt4_teacher | 17,083 | 14 | **0.157** | 0.074 | alpaca | 70% | 78% |
| t0 | 79,046 | 33 | **0.150** | 0.056 | gpt4_teacher | 81% | 93% |
| self_instruct (= super_nat.) | 76,625 | 19 | 0.118 | 0.068 | gpt4_teacher | 54% | 73% |
| evol_code | 41,067 | 23 | 0.117 | 0.036 | self_instruct | 75% | 88% |
| arxiv_math | 49,965 | 7 | 0.114 | 0.027 | dolly | **84%** | **94%** |
| alpaca | 51,280 | 11 | 0.094 | 0.067 | gpt4_teacher (0.107 > its own 0.094) | 29% | 44% |
| evol | 26,467 | 22 | 0.076 | 0.060 | gpt4_teacher (0.092 > its own 0.076) | 22% | 43% |
| lamini | 1,655,343 | 18 | 0.063 | 0.055 | gpt4_teacher (0.083 > its own 0.063) | 40% | 51% |
| dolly | 10,515 | 9 | 0.061 | 0.040 | alpaca | 52% | 77% |

Over the whole dataset: mean pairwise cosine 0.061, overall same-source 15-NN 56% (chance 11%), linear-probe accuracy 71.1% (chance 11%), silhouette 0.01.

## Analysis
1. **Prompts are diverse inside every source.** Within-source cosine is only 0.06–0.16, against 0.061 for two random prompts from the whole dataset. No source is a set of near-copies, except for the repeated templates in `gpt4_teacher`.
2. **The sources fall into three groups.**
   - **Distinct sources with their own region of the map:**
     - `arxiv_math`: short science questions ("How does gilbert damping work?"), one compact island; 84% same-source neighbours, 94% probe recall.
     - `t0`: templated QA ("Q: … Options: - … A:"); 81% and 93%.
     - `evol_code`: programming tasks; 75% and 88%.
     - `gpt4_teacher`: many small tight clusters, which are the repeated templates; 70% and 78%.
     - Their between-source similarity is low (0.03–0.07), so these are genuinely different kinds of prompts.
   - **General instruction sources that overlap heavily:** `alpaca`, `evol` and, to a lesser degree, `self_instruct`.
     - An `evol` prompt has more `alpaca` neighbours (25%) than `evol` neighbours (22%), and the probe confuses the two 16–20% of the time. That fits Evol-Instruct being generated from Alpaca seed instructions.
     - For `alpaca` and `evol`, the average similarity to `gpt4_teacher` is higher than to their own source: same task-style writing ("Rewrite…", "Classify…", "Explain…").
   - **`lamini` covers almost the whole map** except the math and code islands. It has the second-lowest within-source similarity (0.063). Its neighbours are spread over `alpaca` (12%), `gpt4_teacher` (11%), `dolly` (10%) and `t0` (9%). It looks like a mixture that imitates the other sources' styles.
3. **`dolly` is the most diverse source but still has its own style.** It has the lowest within-source similarity (0.061): many topics, human-written. But 52% of its neighbours are `dolly` and the probe recognises it 77% of the time. It sits in its own part of the map (short, factual "What/Which/Name …" questions, median 9 words). The sources closest to it are `alpaca` (11% of neighbours) and `lamini` (9%).
4. **The sources differ locally, not globally.** The silhouette score is about 0: sources are not separate global clusters. But nearest neighbours and a linear probe identify the source 56% and 71% of the time, against 11% chance. Sources differ by phrasing and format (templates, length, domain words) more than by broad topic.

## Link to the inverter results (`../2026-11-17_1m100k_eval/`)
- Our 100k training set is 85% `lamini`, plus `self_instruct` (labelled `super_natural_instructions`), `t0`, `arxiv_math`, `evol_code`, `evol` and `gpt4_teacher`. It has no `alpaca` and no `dolly`.
- `dolly` stands apart from the rest (77% probe recall), which is consistent with the 100k model losing about 8 BLEU on Dolly against the 14k-Dolly model.
- The rule that removed system-prompt rows also removed `alpaca`, which is the source closest to `dolly`. A next selection could build the text as `system + user` instead of dropping those rows.
- The similarity differences between `dolly` and its nearest sources are small (0.049 vs 0.042 mean cosine), so this is a lead to test, not a proven cause.

## Caveats
- MiniLM similarity mostly reflects meaning and phrasing, and inputs are cut at 128 tokens (this affects some `t0` prompts and the `evol` and `evol_code` prompts with long inputs).
- The neighbour, probe and UMAP numbers use 10,000 prompts per source. `dolly` (10,515) and `gpt4_teacher` (17,083) are almost fully covered; `lamini` is covered at 0.6%.
- The 138 MB of sample embeddings and the sample with UMAP coordinates are not copied here. They are in the kernel's output (`om_source_map/sample_emb.npy`, `sample_umap.parquet`).
