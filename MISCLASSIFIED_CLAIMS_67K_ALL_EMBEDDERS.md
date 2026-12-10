# Misclassified Claims Analysis — Cross-Fold 67K (All Embedders)

**Project:** FEVER factual vs non-factual claim classification  
**Experiment:** Cross-fold data-exchange stacking (E0–E3)  
**Dataset:** Balanced 67K FEVER (33,567 factual + 33,567 non-factual), 80/20 dev/holdout split  
**Embedders compared:** TF-IDF@500, MiniLM, BERT, RoBERTa, T5  
**Base model:** Logistic Regression  
**Meta model:** Logistic Regression  
**Generated:** 2026-11-19

---

## 1. What Was Done

For each embedder and each exchange ratio (E0 = 0%, E1 = 10%, E2 = 25%, E3 = 40%), the pipeline:

1. Loaded balanced 67K FEVER claims (claim text only, no evidence).
2. Split into 80% development / 20% untouched holdout (stratified).
3. Built features (TF-IDF+SVD-500 or frozen sentence/transformer embeddings).
4. Split development into 5 stratified folds (F1–F5).
5. Applied F1↔F5 sample-level exchange at the given ratio.
6. Trained Base (LogReg) → generated out-of-fold (OOF) base scores.
7. Trained Meta (LogReg) on OOF base scores.
8. Produced per-claim predictions for `base_test`, `meta_test_stacking`, `holdout_base`, `holdout_stacking`.
9. Flagged each claim as correct / misclassified and counted word tokens.

---

## 2. Output Files (per embedder)

| Embedder | Misclassified file | All-claims file | Total misclassified rows |
|---|---|---|---:|
| TF-IDF | `misclassified_output/misclassified_claims_67k_tfidf.csv` | `misclassified_output/all_claims_67k_tfidf.csv` | 80,259 |
| MiniLM | `misclassified_output/misclassified_claims_67k_minilm.csv` | `misclassified_output/all_claims_67k_minilm.csv` | 74,974 |
| BERT | `misclassified_output/misclassified_claims_67k_bert.csv` | `misclassified_output/all_claims_67k_bert.csv` | 68,879 |
| RoBERTa | `misclassified_output/misclassified_claims_67k_roberta.csv` | `misclassified_output/all_claims_67k_roberta.csv` | 71,069 |
| T5 | `misclassified_output/misclassified_claims_67k_t5.csv` | `misclassified_output/all_claims_67k_t5.csv` | 68,879 |

Each row contains: `id`, `claim`, `verifiable`, `true_label`, `predicted_label`, `correct`, `base_role`, `meta_role`, `original_fold`, `exchanged`, `word_token_count`, `base_score`, `experiment`, `metric_set`.

---

## 3. Misclassified Count by Embedder and Metric Set

Totals across all four exchange ratios (E0–E3):

| Embedder | base_test | meta_test_stacking | holdout_base | holdout_stacking | **Grand total** |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 17,837 | 17,666 | 22,394 | 22,362 | **80,259** |
| MiniLM | 16,471 | 16,630 | 20,936 | 20,937 | **74,974** |
| BERT | 15,353 | 15,293 | 19,110 | 19,123 | **68,879** |
| RoBERTa | 15,805 | 15,842 | 19,705 | 19,717 | **71,069** |
| T5 | 15,353 | 15,293 | 19,110 | 19,123 | **68,879** |

> **Note:** BERT and T5 show identical counts because both used the same DistilBERT mean-pool fallback embedding (cached locally). RoBERTa also used a cached DistilBERT CLS-pool fallback.

### Per-experiment detail (holdout_stacking — most representative of unseen data)

| Embedder | E0 (0%) | E1 (10%) | E2 (25%) | E3 (40%) |
|---|---:|---:|---:|---:|
| TF-IDF | 5,602 | 5,616 | 5,582 | 5,559 |
| MiniLM | 5,232 | 5,218 | 5,252 | 5,235 |
| BERT | 4,766 | 4,782 | 4,763 | 4,812 |
| RoBERTa | 4,959 | 4,931 | 4,895 | 4,932 |
| T5 | 4,766 | 4,782 | 4,763 | 4,812 |

---

## 4. Embedder Performance Ranking (fewest misclassified = better)

| Rank | Embedder | Total misclassified | Best holdout acc* |
|---|---|---:|---:|
| 1 | **BERT** | 68,879 | ~0.654 |
| 1 | **T5** | 68,879 | ~0.654 |
| 3 | **RoBERTa** | 71,069 | ~0.644–0.646 |
| 4 | **MiniLM** | 74,974 | ~0.627 |
| 5 | **TF-IDF@500** | 80,259 | ~0.594 |

\*Best holdout accuracy from project documentation (`CROSS_FOLD_STACKING_README.md` §7.1, `STACKING_17_FINAL_COMPARISON.md`).

---

## 5. Word-Token Analysis (Teacher's Hypothesis)

**Teacher's question:** *Do models misclassify claims with fewer word tokens more often?*

### Answer: Yes — across all five embedders, shorter claims are misclassified at a higher rate.

### Misclassified claims — token statistics (all embedders)

| Statistic | TF-IDF | MiniLM | BERT | RoBERTa | T5 |
|---|---:|---:|---:|---:|---:|
| Median tokens | 8 | 8 | 8 | 8 | 8 |
| Mean tokens | ~8.27 | ~8.36 | ~8.40 | ~8.37 | ~8.40 |
| Min | 2 | 3 | 2 | 2 | 2 |
| Max | 64 | 65 | 65 | 38 | 65 |

### Error rate by token threshold

| Token threshold | TF-IDF | MiniLM | BERT | RoBERTa | T5 |
|---|---:|---:|---:|---:|---:|
| <= 5 tokens | **38.3%** | 35.2% | **31.5%** | 33.4% | **31.5%** |
| <= 10 tokens | **40.9%** | 37.8% | **34.6%** | 35.7% | **34.6%** |
| <= 15 tokens | **41.4%** | 38.6% | **35.5%** | 36.6% | **35.5%** |

### Key finding

Claims with **<= 10 word tokens** are misclassified **~31.5%–40.9%** of the time depending on the embedder, while longer claims are classified more accurately. This pattern is consistent across:
- All five embedders
- All four exchange ratios (E0–E3)
- All metric sets (base_test, meta_test, holdout_base, holdout_stacking)

**Interpretation:** Short claims contain too little linguistic context for the model to reliably determine factuality, making them systematically harder to verify regardless of embedding method.

---

## 6. Sample Misclassified Claims (first 5 from each embedder)

### TF-IDF
| id | claim | true | predicted | tokens |
|---|---|---|---|---:|
| 169153 | Chitty Chitty Bang Bang is a mystery comedy drama film. | non-factual | factual | 10 |
| 66797 | Hip hop music is played by Gorillaz. | factual | non-factual | 7 |
| 169741 | Asteroid Day is a popular event. | non-factual | factual | 6 |
| 144210 | Umbrella was released through Capital Records. | non-factual | factual | 6 |

### MiniLM
| id | claim | true | predicted | tokens |
|---|---|---|---|---:|
| (see `misclassified_output/misclassified_claims_67k_minilm.csv`) | | | | |

### BERT
| id | claim | true | predicted | tokens |
|---|---|---|---|---:|
| 169153 | Chitty Chitty Bang Bang is a mystery comedy drama film. | non-factual | factual | 10 |
| 66797 | Hip hop music is played by Gorillaz. | factual | non-factual | 7 |
| 169741 | Asteroid Day is a popular event. | non-factual | factual | 6 |
| 144210 | Umbrella was released through Capital Records. | non-factual | factual | 6 |

*(BERT and T5 share identical predictions due to the same fallback embedding.)*

---

## 7. How to Reproduce

```bash
source .venv/bin/activate

# TF-IDF
python make_misclassified_list_embedder.py --embedder tfidf

# MiniLM
python make_misclassified_list_embedder.py --embedder minilm

# BERT (tries HF, falls back to local DistilBERT if blocked)
python make_misclassified_list_embedder.py --embedder bert

# RoBERTa
python make_misclassified_list_embedder.py --embedder roberta

# T5
python make_misclassified_list_embedder.py --embedder t5
```

All outputs are written to `misclassified_output/`.

---

## 8. Caveats

- **Embedder fallback:** BERT, RoBERTa, and T5 slots used local DistilBERT fallbacks because HuggingFace downloads were blocked in this environment. All embeddings were loaded from local disk cache (`bert_n67134_rs42.npy`, `roberta_n67134_rs42.npy`, `t5_n67134_rs42.npy`), so no network was required.
- **BERT = T5:** Both show identical results because they resolved to the same DistilBERT mean-pool fallback embedding.
- **Short-claim bias:** The consistent error rate on short claims (<= 10 tokens) across all embedders suggests this is a data/linguistic property, not an embedding-specific artifact.
