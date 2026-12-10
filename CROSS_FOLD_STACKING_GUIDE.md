# Cross-Fold Data-Exchange Stacking — Project Guide

**Project:** FEVER claim-only factual vs non-factual binary classification  
**File location:** `/home/luk_viper/ML/`  
**Related docs:** `CROSS_FOLD_STACKING_README.md`, `STACKING_17_FINAL_COMPARISON.md`

---

## 1. What It Is

Cross-fold data-exchange stacking is a variant of **stacked generalization (stacking)** where:

1. Development data is split into **5 explicit folds (F1–F5)** with defined roles.
2. Samples can optionally be **exchanged between F1 and F5** at controlled ratios (E0–E3).
3. Base models produce **out-of-fold (OOF)** predictions so they never see their own training data.
4. A **meta model** combines base predictions to make the final decision.
5. Everything is evaluated on a **held-out 20% test set** that was never used during stacking.

In short: standard OOF stacking + explicit fold roles + controlled train/test overlap experiment.

---

## 2. Data Split

| Step | Fraction | Size (4k balanced) | Size (67k balanced) | Purpose |
|---|---|---|---|---|
| **Holdout** | 20% | 800 claims | 13,427 claims | Final test — never touched during training |
| **Development** | 80% | 3,200 claims | 53,707 claims | Used for all stacking folds |

The development set is then split into **5 equal stratified folds** (F1–F5).

**Seed:** 42 | **Holdout fraction:** 0.2 | **N folds:** 5

---

## 3. Fold Roles (F1–F5)

Before any exchange, each fold has a specific role:

| Role | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| **Base train** | ✅ | ✅ | ✅ | ✅ | ❌ |
| **Base test** | ❌ | ❌ | ❌ | ❌ | ✅ |
| **Meta train** | ❌ | ✅ | ✅ | ✅ | ✅ |
| **Meta test** | ✅ | ❌ | ❌ | ❌ | ❌ |

**What this means:**
- **Base models** train on F1–F4 and predict on F5 (held-out fold for that round).
- **Meta model** trains on OOF predictions from F2–F5 and is tested on F1.
- This guarantees the meta model never sees base predictions on data the base was trained on.

---

## 4. Sample Exchange (E0–E3)

The project's experimental twist: swap equal-sized stratified subsets between **F1 and F5** before assigning roles.

| Experiment | Exchange Ratio | What is swapped |
|---|---|---|
| **E0** | 0% | No exchange — pure standard OOF stacking |
| **E1** | 10% | Swap 10% of samples between F1 and F5 |
| **E2** | 25% | Swap 25% |
| **E3** | 40% | Swap 40% |

**Properties of the exchange:**
- Stratified: label balance (factual / non-factual) is preserved.
- Equal-size: the same number of samples moves from F1→F5 as from F5→F1.
- Controlled overlap: creates deliberate train/test distribution overlap so you can measure if it helps or hurts.

**Why do this?** In real stacking, base models are trained on slightly different data than they predict. Cross-fold exchange lets you study whether controlled overlap improves meta-model performance.

---

## 5. How Stacking Runs

1. **Base OOF scores:** Each base classifier is trained with inner cross-folding on base-train rows and applied to base-test rows → out-of-fold probability scores for every development sample.
2. **Meta features:** Those OOF scores become input features for the meta model.
3. **Meta training:** Meta model trains on meta-train fold features (F2–F5 after exchange).
4. **Holdout evaluation:** Base models are retrained on all development data (with exchange rules), applied to the holdout set, and the meta model makes the final prediction on those holdout base scores.

**Metrics:** Holdout accuracy, F1, ROC-AUC.

**Base pool (15 individual classifiers):**
Logistic Regression, Perceptron, LDA, KNN, Decision Tree, Extra Trees, Random Forest, AdaBoost, Gradient Boosting, SVM, Naive Bayes, MLP, XGBoost, LightGBM, CatBoost.
*(Voting and nested Stacking excluded as bases.)*

**Meta model:** Top-K (default 3) of the same classifiers, ranked by validation accuracy on development data.

**Base model substitutions on 67k:**
- Gradient Boosting → `HistGradientBoosting` (speed).
- KNN and MLP dropped (too slow on ~50k+ samples).

---

## 6. Cross-Fold vs Normal Stacking — Results

Both methods ran on **identical 80/20 splits and features** across 10 cells (2 sizes × 5 embedders).

### Head-to-head (best holdout per cell)

| Size | Embedder | Normal Best (Meta) | Acc | Cross-fold Best (Meta) | Acc | Δ Acc | Winner |
|---|---|---|---:|---|---:|---:|---|
| 4k | bert | Extra Trees | 0.6175 | **E2** LDA | **0.6375** | +0.020 | **cross-fold** |
| 4k | t5 | Extra Trees | 0.6175 | **E2** LDA | **0.6375** | +0.020 | **cross-fold** |
| 4k | minilm | Logistic Regression | 0.5888 | **E2** LogReg | **0.6112** | +0.023 | **cross-fold** |
| 4k | roberta | Gradient Boosting | 0.6050 | **E3** LDA | **0.6275** | +0.023 | **cross-fold** |
| 4k | tfidf | LightGBM | 0.5212 | **E1** GradBoost | **0.5738** | +0.053 | **cross-fold** |
| 67k | bert | Logistic Regression | 0.6536 | E2 LogReg | 0.6533 | −0.000 | tie |
| 67k | t5 | Logistic Regression | 0.6536 | E2 LogReg | 0.6533 | −0.000 | tie |
| 67k | minilm | LightGBM | **0.6240** | E0 SVM | 0.6220 | −0.002 | **normal** |
| 67k | roberta | LogReg | 0.6435 | **E0** SVM | **0.6446** | +0.001 | **cross-fold** |
| 67k | tfidf | GradBoost | 0.6002 | **E0** LightGBM | **0.6024** | +0.002 | **cross-fold** |

**Tally (10 head-to-heads):**
- **Cross-fold wins: 7**
- **Normal wins: 1**
- **Tie: 2**

### Key Patterns
- **On 4k:** Cross-fold wins clearly, especially on TF-IDF (+5.3 points). Exchange helps most when data is scarce.
- **On 67k:** Both methods converge around 0.65. With more data, the exchange trick matters much less; E0 (no exchange) is often best or tied.
- **Best embedders:** BERT / T5 (≈0.65 on 67k). TF-IDF is weakest everywhere.
- **Best metas:** LDA, Logistic Regression, SVM, LightGBM, Extra Trees, Gradient Boosting (varies by size/embedder).

---

## 7. Leakage Control

The project includes a strict leakage validator (`cross_fold_stacking/leakage.py`) that checks:

- **Role exclusivity:** no sample has two conflicting roles.
- **Partition:** every development sample is assigned exactly once.
- **Equal swap:** `|A| = |B|` for exchanged subsets.
- **Holdout disjointness:** no holdout claim ID appears in development folds.
- **OOF for meta-train/test:** meta features are genuinely out-of-fold.
- **Cross-model exposure report:** verifies no base model was trained and tested on the same data.

This is important because stacking can easily leak information if base predictions on training data are fed to the meta model. The OOF + role design prevents this.

---

## 8. Is the Technique New?

### Not new (established ideas)
| Component | Origin | Status |
|---|---|---|
| Stacked generalization (stacking) | Wolpert, 1992 | Classic ensemble method |
| Out-of-fold (OOF) predictions | Standard K-fold CV practice | Used in `sklearn.ensemble.StackingClassifier` |
| Super Learner | van der Laan et al., 2007 | Well-known stacking with cross-validation |
| Blending | Holdout-set stacking | Common practical alternative |

### Project-specific (experimental)
The **F1↔F5 sample exchange** at ratios E0–E3 is **not** a widely recognized standard algorithm. It is an experimental variant designed for this project to study whether controlled train/test overlap helps or hurts stacking performance.

### Honest framing for your report/viva
> *"The core stacking and out-of-fold ideas are established (Wolpert 1992; Super Learner). The explicit F1–F5 role table with controlled sample exchange is this project's own experimental design, compared against normal stacking as a baseline."*

---

## 9. How to Explain It to Your Teacher

### 30-second version
> *"Cross-fold stacking is an ensemble method. I split the training data into five folds with different roles — some train the base models, some test them, and a separate set trains the meta model that combines their predictions. I also tried swapping samples between folds (0% to 40%) to see if controlled overlap helps. On the smaller 4k dataset, cross-fold beat normal stacking in most cases, giving up to +5% accuracy. On the large 67k dataset, both methods converged at about 65%."*

### 2-minute version (viva)
> *"Standard stacking trains base models on out-of-fold data and feeds their predictions to a meta model. Cross-fold stacking formalizes this with five explicit roles (F1–F5) and adds a controlled sample-exchange between the meta-test fold and the base-test fold. E0 means no exchange; E1–E3 swap 10%, 25%, 40% of samples. I compared this against normal stacking using 15 base classifiers and a top-K meta model, on identical 80/20 splits. The cross-fold version won 7 out of 10 head-to-heads, with the biggest gains on the small dataset where data is scarce. With 67k claims, both methods converge because there's enough data that overlap stops mattering. I also ran strict leakage checks to make sure no training data leaked into the meta model."*

### Draw this on the board
```
DEVELOPMENT (80%)
┌─────────┬─────────┬─────────┬─────────┬─────────┐
│   F1    │   F2    │   F3    │   F4    │   F5    │
├─────────┼─────────┼─────────┼─────────┼─────────┤
│ Meta Test│ Meta Train│ Meta Train│ Meta Train│ Base Test│
│ Base Train│ Base Train│ Base Train│ Base Train│────────│
└─────────┴─────────┴─────────┴─────────┴─────────┘
          ▲ Base models train on F1-F4, predict on F5
          ▲ Meta model trains on base predictions (OOF)
          ▲ Exchange: swap samples between F1 and F5 (E0-E3)

HOLDOUT (20%) — final test, never seen during stacking
```

---

## 10. Key Files in This Project

| File | What it shows |
|---|---|
| `CROSS_FOLD_STACKING_README.md` | Full design, diagrams, E0–E3 explanation, leakage checklist, how to run |
| `STACKING_17_FINAL_COMPARISON.md` | Head-to-head results table (cross-fold vs normal stacking) |
| `FEVER_LITERATURE_COMPARISON.md` | Dataset provenance + honest comparison vs published work |
| `cross_fold_stacking/folds.py` | 5-fold role allocation code |
| `cross_fold_stacking/exchange.py` | The sample-swap logic |
| `cross_fold_stacking/leakage.py` | Leakage validation checks |
| `cross_fold_stacking/oof.py` | Out-of-fold base probability scores |
| `stacking_17/normal_stack.py` | Normal stacking baseline |
| `stacking_17/cross_fold_stack.py` | Cross-fold stacking implementation |
| `stacking_17/runner.py` | Orchestrates both methods, writes results |
| `stacking_17/classifiers.py` | 15-base classifier pool (Voting/Stacking excluded) |
| `stacking_17/ranking.py` | Top-K meta model selection |
| `results_stacking_17/` | Experimental outputs (normal + cross-fold per cell) |

---

## 11. One-Sentence Summary

> *"Cross-fold data-exchange stacking is a leakage-controlled variant of model stacking that assigns development data to five explicit roles (F1–F5), optionally swaps samples between folds (E0–E3), builds out-of-fold base predictions, and trains a top-K meta model — it outperformed normal stacking on 7 of 10 size × embedder cells, with the largest gains on the smaller 4k balanced dataset."*

---

## 12. Anticipated Teacher Questions & Answers

| Question | Answer |
|---|---|
| "What is stacking?" | An ensemble method where predictions from multiple base models are combined by a second-level "meta model" to improve accuracy. |
| "What is out-of-fold (OOF)?" | Predictions made on data that a model was **not** trained on, preventing the meta model from seeing in-sample base predictions (which would leak information). |
| "Why swap samples between folds?" | To study whether controlled train/test distribution overlap helps or hurts stacking performance — especially useful when data is scarce. |
| "Is this a famous technique?" | Standard stacking is ~30 years old (Wolpert 1992). The F1–F5 exchange variant is this project's experimental design. |
| "What is the best result?" | ~65% accuracy on the balanced 67k set (BERT/T5 embeddings, stacking). Above the 50% chance baseline. |
| "Can you compare to official FEVER?" | No — this is claim-only classification without evidence retrieval. Official FEVER requires evidence + 3-way labels + FEVER score. |

---

**End of guide.** Generated for project documentation and viva preparation.