#!/usr/bin/env python3
"""
Cross-fold data-exchange stacking with EXTRA TREES as the meta model
on balanced 67K FEVER data, for all 5 embedders.

Usage:
    source .venv/bin/activate
    python run_cross_fold_meta_et.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from cross_fold_stacking.data import prepare_dataset, load_balanced_frame, split_development_holdout
from cross_fold_stacking.folds import allocate_folds
from cross_fold_stacking.exchange import apply_cross_fold_exchange
from cross_fold_stacking.oof import generate_base_oof_scores
from cross_fold_stacking.models import make_base_model, make_meta_model, clone_model, predict_scores

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_CSV = "/home/luk_viper/ML-Project/training_data.csv"
SAMPLE_TOTAL = 0          # 0 = full balanced (~67,134 total)
HOLDOUT_FRACTION = 0.20
N_FOLDS = 5
RANDOM_SEED = 42
EXCHANGE_RATIOS = [0.0, 0.10, 0.25, 0.40]
EXP_NAME = {0.0: "E0", 0.10: "E1", 0.25: "E2", 0.40: "E3"}
EMBEDDERS = ["tfidf", "minilm", "bert", "roberta", "t5"]

OUT_DIR = Path("misclassified_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def count_tokens(text: str) -> int:
    return len(str(text).split())


def run_one_embedder(embedder: str):
    print(f"\n{'='*70}")
    print(f"Embedder: {embedder} | Meta Model: ExtraTreesClassifier")
    print(f"{'='*70}")

    # --- Load balanced 67K ---
    balanced = load_balanced_frame(DATA_CSV, SAMPLE_TOTAL, RANDOM_SEED)
    dev, holdout = split_development_holdout(balanced, HOLDOUT_FRACTION, RANDOM_SEED)

    # --- Build features ---
    data = prepare_dataset(
        data_csv=DATA_CSV,
        sample_total=SAMPLE_TOTAL,
        holdout_fraction=HOLDOUT_FRACTION,
        random_seed=RANDOM_SEED,
        embedder=embedder,
        svd_dim=500,
    )
    X_dev = data.X_dev
    X_te = data.X_holdout
    y_dev = dev["label"].to_numpy()
    y_hold = holdout["label"].to_numpy()
    print(f"  Features: {data.feature_name}, X_dev={X_dev.shape}, X_holdout={X_te.shape}")

    # --- 5 folds ---
    folds = allocate_folds(y_dev, n_folds=N_FOLDS, random_seed=RANDOM_SEED)
    dev = dev.copy()
    dev["fold"] = folds.fold_id

    all_rows = []

    for ratio in EXCHANGE_RATIOS:
        label = EXP_NAME[ratio]
        exchange = apply_cross_fold_exchange(
            folds, y_dev, exchange_ratio=ratio, random_seed=RANDOM_SEED
        )

        # Base OOF scores
        base_est = make_base_model("logistic", RANDOM_SEED)
        oof = generate_base_oof_scores(
            X_dev, y_dev, exchange, base_est, oof_folds=N_FOLDS, random_seed=RANDOM_SEED
        )
        base_fitted = oof.base_fitted

        # --- Base predictions on base_test ---
        bt_idx = exchange.base_test_idx
        _, s_bt = predict_scores(base_fitted, X_dev[bt_idx])
        y_bt_pred = (s_bt >= 0.5).astype(int)
        for i, idx in enumerate(bt_idx):
            row = dev.iloc[idx]
            all_rows.append({
                "experiment": label,
                "exchange_ratio": ratio,
                "metric_set": "base_test",
                "id": row["id"],
                "claim": row["claim"],
                "verifiable": row["verifiable"],
                "true_label": int(row["label"]),
                "true_label_name": "non-factual" if row["label"] == 1 else "factual",
                "predicted_label": int(y_bt_pred[i]),
                "predicted_label_name": "non-factual" if y_bt_pred[i] == 1 else "factual",
                "correct": bool(y_bt_pred[i] == row["label"]),
                "base_role": "test",
                "meta_role": exchange.meta_role[idx],
                "original_fold": int(exchange.original_fold[idx]),
                "exchanged": bool(exchange.exchanged[idx]),
                "word_token_count": count_tokens(row["claim"]),
                "base_score": float(s_bt[i]),
                "meta_model": "ExtraTreesClassifier",
            })

        # --- Meta model: ExtraTrees on OOF scores ---
        mt_idx = exchange.meta_train_idx
        mte_idx = exchange.meta_test_idx
        X_meta_tr = oof.scores[mt_idx].reshape(-1, 1)
        X_meta_te = oof.scores[mte_idx].reshape(-1, 1)
        meta = clone_model(make_meta_model("extra_trees", RANDOM_SEED))
        meta.fit(X_meta_tr, y_dev[mt_idx])

        _, s_meta = predict_scores(meta, X_meta_te)
        y_meta_pred = (s_meta >= 0.5).astype(int)
        for i, idx in enumerate(mte_idx):
            row = dev.iloc[idx]
            all_rows.append({
                "experiment": label,
                "exchange_ratio": ratio,
                "metric_set": "meta_test_stacking",
                "id": row["id"],
                "claim": row["claim"],
                "verifiable": row["verifiable"],
                "true_label": int(row["label"]),
                "true_label_name": "non-factual" if row["label"] == 1 else "factual",
                "predicted_label": int(y_meta_pred[i]),
                "predicted_label_name": "non-factual" if y_meta_pred[i] == 1 else "factual",
                "correct": bool(y_meta_pred[i] == row["label"]),
                "base_role": "train",
                "meta_role": "test",
                "original_fold": int(exchange.original_fold[idx]),
                "exchanged": bool(exchange.exchanged[idx]),
                "word_token_count": count_tokens(row["claim"]),
                "base_score": float(oof.scores[idx]),
                "meta_model": "ExtraTreesClassifier",
            })

        # --- Holdout: base predictions ---
        _, s_h_base = predict_scores(base_fitted, X_te)
        y_h_base_pred = (s_h_base >= 0.5).astype(int)
        for i in range(len(holdout)):
            row = holdout.iloc[i]
            all_rows.append({
                "experiment": label,
                "exchange_ratio": ratio,
                "metric_set": "holdout_base",
                "id": row["id"],
                "claim": row["claim"],
                "verifiable": row["verifiable"],
                "true_label": int(row["label"]),
                "true_label_name": "non-factual" if row["label"] == 1 else "factual",
                "predicted_label": int(y_h_base_pred[i]),
                "predicted_label_name": "non-factual" if y_h_base_pred[i] == 1 else "factual",
                "correct": bool(y_h_base_pred[i] == row["label"]),
                "base_role": "holdout",
                "meta_role": "holdout",
                "original_fold": -1,
                "exchanged": False,
                "word_token_count": count_tokens(row["claim"]),
                "base_score": float(s_h_base[i]),
                "meta_model": "ExtraTreesClassifier",
            })

        # --- Holdout: stacking (ExtraTrees meta on base scores) ---
        X_meta_h = s_h_base.reshape(-1, 1)
        _, s_h_stack = predict_scores(meta, X_meta_h)
        y_h_stack_pred = (s_h_stack >= 0.5).astype(int)
        for i in range(len(holdout)):
            row = holdout.iloc[i]
            all_rows.append({
                "experiment": label,
                "exchange_ratio": ratio,
                "metric_set": "holdout_stacking",
                "id": row["id"],
                "claim": row["claim"],
                "verifiable": row["verifiable"],
                "true_label": int(row["label"]),
                "true_label_name": "non-factual" if row["label"] == 1 else "factual",
                "predicted_label": int(y_h_stack_pred[i]),
                "predicted_label_name": "non-factual" if y_h_stack_pred[i] == 1 else "factual",
                "correct": bool(y_h_stack_pred[i] == row["label"]),
                "base_role": "holdout",
                "meta_role": "holdout",
                "original_fold": -1,
                "exchanged": False,
                "word_token_count": count_tokens(row["claim"]),
                "base_score": float(s_h_base[i]),
                "meta_model": "ExtraTreesClassifier",
            })

    all_df = pd.DataFrame(all_rows)
    all_path = OUT_DIR / f"all_claims_67k_{embedder}_meta_ET.csv"
    all_df.to_csv(all_path, index=False)

    misclassified = all_df[~all_df["correct"]].copy()
    mis_path = OUT_DIR / f"misclassified_claims_67k_{embedder}_meta_ET.csv"
    misclassified.to_csv(mis_path, index=False)

    print(f"  Saved all claims -> {all_path} ({len(all_df):,} rows)")
    print(f"  Saved misclassified -> {mis_path} ({len(misclassified):,} rows)")

    # Holdout stacking accuracy summary
    hold = all_df[(all_df["metric_set"] == "holdout_stacking")]
    hold_acc = hold.groupby("experiment")["correct"].mean()
    print(f"  Holdout stacking accuracy by experiment:")
    for exp, acc in hold_acc.items():
        print(f"    {exp}: {acc:.4f}")

    return len(misclassified), hold_acc.to_dict()


def main():
    results = {}
    for emb in EMBEDDERS:
        try:
            n_mis, hold_acc = run_one_embedder(emb)
            results[emb] = {"n_misclassified": n_mis, "holdout_acc": hold_acc}
        except Exception as exc:
            print(f"  ERROR for {emb}: {exc}")
            results[emb] = {"error": str(exc)}

    print("\n" + "="*70)
    print("SUMMARY: Holdout stacking accuracy with ExtraTrees meta model")
    print("="*70)
    for emb, res in results.items():
        if "error" in res:
            print(f"  {emb}: ERROR - {res['error']}")
        else:
            acc_str = " | ".join([f"{k}={v:.4f}" for k, v in sorted(res["holdout_acc"].items())])
            print(f"  {emb}: {acc_str}")


if __name__ == "__main__":
    main()
