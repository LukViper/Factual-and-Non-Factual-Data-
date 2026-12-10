# Statistical Validation — Factual vs Non-Factual

Source artifacts only: `MASTER_stacking_17.xlsx`, `all_holdout_cross_fold_*_t5.csv`.

## 4k (cross-fold Sentence-T5 holdout)
- n=800, accuracy=0.6288, macro-F1=0.6276, ROC-AUC=0.6753
- Confusion: TN=229, FP=171, FN=126, TP=274
- Z accuracy vs 0.5: z=7.283, p=3.260e-13
- Wilson 95% CI accuracy: [0.5947, 0.6615]
- Welch t (scores factual vs non-factual): t=-9.103, p=6.977e-19, d=-0.644
- Welch t (tokens mis vs ok): t=0.575, p=5.654e-01
- Mann–Whitney tokens: U=76151.5, p=6.424e-01
- McNemar FP vs FN: stat=6.519, p=1.068e-02
- Chi² true×pred: χ²=52.687, p=3.912e-13

## 67k (cross-fold Sentence-T5 holdout)
- n=13427, accuracy=0.6625, macro-F1=0.6625, ROC-AUC=0.7222
- Confusion: TN=4386, FP=2328, FN=2203, TP=4510
- Z accuracy vs 0.5: z=37.670, p=0.000e+00
- Wilson 95% CI accuracy: [0.6545, 0.6705]
- Welch t (scores factual vs non-factual): t=-48.207, p=0.000e+00, d=-0.832
- Welch t (tokens mis vs ok): t=5.703, p=1.216e-08
- Mann–Whitney tokens: U=21377418.0, p=6.604e-09
- McNemar FP vs FN: stat=3.394, p=6.545e-02
- Chi² true×pred: χ²=1418.223, p=2.304e-310

## Normal vs Cross-fold (two-proportion Z on holdout accuracies)

- 4k/bert: Δacc=-0.0025, z=0.104, p=0.9172, p_Holm=1.0000, sig=False
- 4k/minilm: Δacc=+0.0225, z=-0.919, p=0.3583, p_Holm=1.0000, sig=False
- 4k/roberta: Δacc=-0.0050, z=0.206, p=0.8366, p_Holm=1.0000, sig=False
- 4k/t5: Δacc=-0.0037, z=0.155, p=0.8765, p_Holm=1.0000, sig=False
- 4k/tfidf: Δacc=+0.0525, z=-2.110, p=0.0349, p_Holm=0.3490, sig=False
- 67k/bert: Δacc=-0.0033, z=0.564, p=0.5727, p_Holm=1.0000, sig=False
- 67k/minilm: Δacc=-0.0019, z=0.327, p=0.7434, p_Holm=1.0000, sig=False
- 67k/roberta: Δacc=-0.0022, z=0.385, p=0.7005, p_Holm=1.0000, sig=False
- 67k/t5: Δacc=-0.0032, z=0.556, p=0.5785, p_Holm=1.0000, sig=False
- 67k/tfidf: Δacc=+0.0022, z=-0.361, p=0.7178, p_Holm=1.0000, sig=False
