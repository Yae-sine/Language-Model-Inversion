# Language Model Inversion

ENIB S7 MIRIN project. It studies **language model inversion**: recovering the hidden prompt given to an LLM from only its next-token probability distribution. It reproduces and extends *Language Model Inversion* (Morris et al., 2023) with Llama-2-7B as the target model and a T5-base inverter. The code builds on the authors' [`vec2text`](https://github.com/vec2text/vec2text) library, imported into `vec2text/`.

## What I worked on

**Training an inverter from precomputed Llama-2 vectors.** I adapted `vec2text` so it trains the `inversion_from_logits_emb` model directly from stored Llama-2 log-probability vectors (32,000-dim per prompt), without loading Llama-2 during training. This needed a dataset builder that produces the same columns as vec2text's own pipeline, plus small fixes in the model, experiment and trainer code. The models were trained on Kaggle T4 GPUs.

**Scaling from Dolly to one-million-instructions.** After a first inverter trained on about 14k Dolly-15k prompts, I wrote a selection script for 100k prompts from `one-million-instructions` (deduplicated, Dolly held out, length-filtered). I also wrote a two-GPU extraction script for the Llama-2 log-probs that caps batch tokens and recomputes non-finite rows on their own.

**Evaluation.** An evaluation script compares inverters on precomputed vectors (BLEU, token F1, exact match, ROUGE, several decoding strategies), including against the authors' released model.

| model | Dolly val BLEU | one-million val BLEU |
|---|---|---|
| T5-base, 14k Dolly prompts (40 epochs) | 22.5 | 4.4 |
| T5-base, 100k one-million-instructions prompts | 14.4 | 25.4 |
| Authors' model (full dataset) | 56.1 | – |

On its own distribution, the 100k model clearly beats the Dolly model, and it often recovers the prompt's template but not its content words. On Dolly it does worse than the 14k in-domain model, so at this scale the prompt distribution matters more than having 7x more data.

**Source analysis of one-million-instructions.** To explain that domain gap, I embedded all 2M unique prompts and measured how the dataset's nine sources differ (cosine similarity, nearest-neighbour purity, a linear probe, UMAP). Sources are separated by phrasing and format rather than broad topic. Dolly has its own style, and my selection rule had also removed `alpaca`, the source closest to Dolly. The analysis also found data-quality issues: `super_natural_instructions` is a copy of `self_instruct`, and `gpt4_teacher` is 81% duplicates.

## Repository layout

- `vec2text/`: upstream library plus my changes. My scripts and Kaggle notebooks are in `vec2text/experiment_scripts/logits/`.
- `results/`: dated training logs, evaluations and analyses. Each analysis folder has its own README with the full results.
- `llama2/`: the initial Llama-2 extraction notebook, written by a teammate.
