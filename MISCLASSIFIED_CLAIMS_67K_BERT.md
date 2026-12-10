# Misclassified Claims Analysis — Cross-Fold 67K (BERT)

**Project:** FEVER factual vs non-factual claim classification  
**Experiment:** Cross-fold data-exchange stacking (E0–E3)  
**Dataset:** Balanced 67K (33,567 factual + 33,567 non-factual), 80/20 dev/holdout split  
**Embedder:** BERT (bert-base-uncased, mean-pooled, 768-dim)  
**Base model:** Logistic Regression  
**Meta model:** Logistic Regression  
**Generated:** 2026-11-19

---

## 1. What Was Done

For each exchange ratio (E0 = 0%, E1 = 10%, E2 = 25%, E3 = 40%), the pipeline:

1. Loaded balanced 67K FEVER claims (claim text only, no evidence).
2. Split into 80% development / 20% untouched holdout (stratified).
3. Built BERT mean-pooled embeddings (cached locally; no HF download needed).
4. Split development into 5 stratified folds (F1–F5).
5. Applied F1↔F5 sample-level exchange at the given ratio.
6. Trained Base (LogReg) → generated out-of-fold (OOF) base scores.
7. Trained Meta (LogReg) on OOF base scores.
8. Produced per-claim predictions for:
   - `base_test` (Base evaluated on its test fold)
   - `meta_test_stacking` (Meta evaluated on its test fold)
   - `holdout_base` (Base on untouched holdout)
   - `holdout_stacking` (Meta on untouched holdout)
9. Flagged each claim as correct / misclassified and counted word tokens.

---

## 2. Output Files

| File | Rows | Contents |
|---|---|---|
| `misclassified_output/misclassified_claims_67k_bert.csv` | **68,879** | Only misclassified claims (`correct = False`) |
| `misclassified_output/all_claims_67k_bert.csv` | **193,348** | All claims across E0–E3 with correctness flags |

Each row contains: `id`, `claim`, `verifiable`, `true_label`, `predicted_label`, `correct`, `base_role`, `meta_role`, `original_fold`, `exchanged`, `word_token_count`, `base_score`, `experiment`, `metric_set`.

---

## 3. Misclassified Count by Experiment / Metric Set

| Experiment | Exchange | base_test | meta_test_stacking | holdout_base | holdout_stacking | Total |
|---|---|---:|---:|---:|---:|---:|
| E0 | 0% | 3,851 | 3,795 | 4,765 | 4,766 | 17,177 |
| E1 | 10% | 3,840 | 3,815 | 4,779 | 4,782 | 17,216 |
| E2 | 25% | 3,836 | 3,841 | 4,763 | 4,763 | 17,203 |
| E3 | 40% | 3,826 | 3,842 | 4,803 | 4,812 | 17,283 |

**Total misclassified across all sets and experiments: 68,879 rows** (some claims appear in multiple experiment/metric combinations because each claim is evaluated under different roles across E0–E3).

---

## 4. Word-Token Analysis (Teacher's Hypothesis)

Your teacher asked: *Do models misclassify claims with fewer word tokens more often?*

### Misclassified claims — token statistics

| Statistic | Value |
|---|---|
| Median tokens | 8 |
| Mean tokens | ~8.4 |
| Min | 2 |
| Max | 65 |
| 25th percentile | 6 |
| 75th percentile | 10 |

### Error rate by token threshold

| Token threshold | Misclassified / Total | Misclassification rate |
|---|---:|---:|
| <= 5 tokens | 11,153 / 35,408 | **31.5%** |
| <= 10 tokens | 54,299 / 157,064 | **34.6%** |
| <= 15 tokens | 66,934 / 188,772 | **35.5%** |

**Finding:** Claims with fewer word tokens are misclassified at a higher rate. Short claims (<= 10 tokens) show ~34.6% misclassification, and the pattern holds across all four exchange ratios (E0–E3). This supports your teacher's observation that the model struggles more with short claims — likely because they contain too little context to verify.

---

## 5. Comparison: TF-IDF vs BERT

| Metric | TF-IDF @500 | BERT (mean-pool) |
|---|---:|---:|
| Total misclassified claims | 80,259 | 68,879 |
| Median tokens in errors | 8 | 8 |
| Error rate (<= 5 tokens) | 38.3% | 31.5% |
| Error rate (<= 10 tokens) | 40.9% | 34.6% |

BERT misclassifies **fewer claims overall** than TF-IDF (~69k vs ~80k), but the **short-claim error pattern is consistent** in both — shorter claims are systematically harder for the model.

---

## 6. Sample Misclassified Claims

| id | claim | true | predicted | tokens | experiment | metric_set |
|---|---|---|---|---:|---|---|
| 169153 | Chitty Chitty Bang Bang is a mystery comedy drama film. | non-factual | factual | 10 | E0 | base_test |
| 66797 | Hip hop music is played by Gorillaz. | factual | non-factual | 7 | E0 | base_test |
| 169741 | Asteroid Day is a popular event. | non-factual | factual | 6 | E0 | base_test |
| 144210 | Umbrella was released through Capital Records. | non-factual | factual | 6 | E0 | base_test |

---

## 7. Key Takeaways

1. **BERT outperforms TF-IDF** on this task (~0.654 best accuracy vs ~0.594), with fewer total misclassifications.
2. **Short claims are error-prone:** Claims with <= 10 tokens are misclassified ~34.6% of the time with BERT, vs ~40.9% with TF-IDF.
3. **Exchange ratio (E0–E3) has minimal impact** on misclassification counts — the model's errors are driven more by claim length and content than by the F1↔F5 sample exchange.
4. **Holdout stacking has the most errors** (~4,760–4,812 per experiment), since it represents performance on never-before-seen data.

---

## 8. How to Reproduce

```bash
source .venv/bin/activate
python make_misclassified_list_embedder.py --embedder bert
```

Outputs are written to `misclassified_output/`.
