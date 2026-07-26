# Muraqqam — Arabic Punctuation Restoration

Fine-tuning transformer models to restore Arabic punctuation marks (`. ، ؟ ! : ؛ -`)
in unpunctuated text, for the Muraqam Kaggle competition. Scored by macro-F1 over
the 7 punctuation classes, excluding "no punctuation."

## Task summary

- **Input**: unpunctuated Arabic text (`text` column)
- **Output**: same text with punctuation inserted after words (`final_text` column)
- **Metric**: macro-F1 across 7 classes, computed at the word level, excluding
  the "no punctuation" class
- **Submission**: CSV with `id`, `final_text` columns; non-scored characters
  (parentheses, quotes, digits) must be preserved as-is

## Dataset characteristics (611 training docs)

- Severe class imbalance: 83.7% of word positions have no punctuation;
  `،` is ~30x more frequent than the rarest class (`؟`)
- Document length highly variable: 12 to 6,175 words (median 226)
- Multi-label positions exist (e.g. `؟!` together) — ~550 in the training set
- ~44% of documents exceed a 256-word chunk length, so naive truncation
  silently drops labels for nearly half the dataset if not chunked properly

## Approach history and results

| Model / technique | Split | Val macro-F1 | Notes |
|---|---|---|---|
| `bert-base-multilingual-cased` (baseline) | single 90/10 | — | truncated long docs, no chunking |
| `aubmindlab/bert-base-arabertv02` | single 90/10, chunked | **0.63** | first real result after fixing truncation |
| CAMeLBERT / MARBERT / XLM-R (5-fold ensemble) | 5-fold CV | 0.56–0.59 (partial) | k-fold + multi-arch abandoned — no clear gain over single split for this dataset size |
| `xlm-roberta-large` (standalone) | single 80/10 | lower than AraBERT | multilingual dilution likely hurts on 611 docs |
| AraBERT + discriminative LR (encoder=5e-5, head=2e-4) | single 80/20 | **0.6516** | best result to date |
| AraBERT + CRF layer | single 80/20 | 0.61 | did not beat discriminative-LR baseline |
| `MostafaMaroof/Naqta` (XLM-R-large, punctuation-specialized) fine-tuned | single 80/20 | in progress | warm start from a model already trained for this exact task |

**Current best: discriminative-LR AraBERT, val macro-F1 = 0.6516.**

## Key techniques implemented

- **Word-based chunking** (`chunk_words_labels`): splits long documents into
  ≤`MAX_LEN`-word windows for both training and inference, avoiding the
  truncation bug that silently dropped ~44% of documents' labels
- **Stratified splitting**: composite key on `؟`/`!` presence + length bucket,
  used for both single-split and k-fold experiments, so rare classes and long
  documents are represented proportionally
- **Class-weighted loss**: inverse-frequency weights per class in
  `CrossEntropyLoss`, to stop the imbalanced classes from being ignored
- **Discriminative learning rates**: separate (lower) LR for the pretrained
  encoder vs. (higher) LR for the randomly-initialized classifier head —
  the single best-performing change so far
- **CRF layer**: word-level sequence labeling via `torchcrf`, gathering only
  first-subword hidden states per word before the CRF, so label transitions
  (not just per-token softmax) inform predictions — tried to address
  systematic `؛→،` confusion found via error analysis, did not beat the
  simpler discriminative-LR run
- **Warm-starting from a task-specialized checkpoint** (`Naqta`): rather than
  starting from a generic language model, continuing fine-tuning from a model
  already trained for Arabic punctuation restoration on 1.4M+ paragraphs

## Error analysis findings (from confusion matrix on best model)

- `!` is the weakest class (F1≈0.15) — errors are scattered across many
  wrong classes rather than one dominant confusion, suggesting insufficient
  training exposure rather than a fixable systematic pattern
- `؛` (F1≈0.40) has a **systematic** confusion: most errors go to `،`
  specifically, meaning the model detects "there's a boundary here" but
  can't distinguish boundary *strength* — motivated trying the CRF layer


## Open ideas not yet fully explored

- **Naqta + AraBERT ensemble**: averaging softmax probabilities across both
  fine-tuned models, with explicit label-index remapping since their internal
  orderings differ

## File/pipeline structure

1. Load data, build stratified split (or k-fold splits)
2. `split_to_words_and_labels`: extract (word, punctuation-label) pairs from
   `final_text`, character-level tokenization respecting the 7 valid symbols
3. `chunk_words_labels` + `build_dataset`: chunk long documents, tokenize with
   subword alignment via `word_ids()`, labels only on first subword (`-100`
   elsewhere)
4. Train (`Trainer` + `WeightedTrainer`/discriminative-LR optimizer, or the
   manual CRF training loop)
5. Inference: chunked prediction mirroring training chunk boundaries,
   reconstruct `final_text` from per-word predicted labels
6. Submission: `id`, `final_text` CSV matching competition format
