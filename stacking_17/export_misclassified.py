"""
Rebuild top stacking_17 configs and export holdout misclassified claims.

Default: one best config per size (by holdout F1, then accuracy).
bert preferred over t5 when metrics are identical.

Writes:
  results_stacking_17/MISCLASSIFIED_stacking_17_top.xlsx
  results_stacking_17/<size>_<embedder>/misclassified_top_*.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from cross_fold_stacking.data import prepare_dataset
from cross_fold_stacking.exchange import apply_cross_fold_exchange
from cross_fold_stacking.folds import allocate_folds

from .classifiers import make_meta_estimator, positive_scores
from .cross_fold_stack import _build_base_oof_matrix
from .normal_stack import _oof_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_stacking_17"
MASTER = OUT / "MASTER_stacking_17.xlsx"
DATA_CSV = "/home/luk_viper/ML-Project/training_data.csv"
RS = 42
EMB_PREF = {"bert": 0, "minilm": 1, "roberta": 2, "tfidf": 3, "t5": 9}


def _holdout_frame(data) -> pd.DataFrame:
    h = data.holdout.copy()
    if "id" not in h.columns:
        h = h.reset_index(drop=True)
        h["id"] = h.index.astype(str)
    h["true_label"] = h["label"]
    h["true_name"] = np.where(h["label"] == 0, "factual", "non-factual")
    return h


def mis_rows(hold: pd.DataFrame, y_pred: np.ndarray, scores: np.ndarray, **meta) -> pd.DataFrame:
    df = hold.copy()
    df["pred_label"] = y_pred
    df["pred_name"] = np.where(y_pred == 0, "factual", "non-factual")
    df["score"] = scores
    df["correct"] = df["true_label"].to_numpy() == y_pred
    bad = df.loc[~df["correct"]].copy()
    for k, v in meta.items():
        bad[k] = v
    cols = [
        "size", "embedder", "method", "meta_model", "experiment", "exchange_ratio",
        "id", "claim", "true_name", "pred_name", "true_label", "pred_label", "score",
    ]
    return bad[[c for c in cols if c in bad.columns]].reset_index(drop=True)


def run_normal_mis(data, size: str, embedder: str, meta_name: str) -> pd.DataFrame:
    y_dev = data.development["label"].to_numpy()
    stack_cv = 2 if len(y_dev) > 10000 else 3
    print(f"  building normal OOF ({stack_cv}-fold)...", flush=True)
    oof, _names, fitted = _oof_matrix(data.X_dev, y_dev, RS, n_splits=stack_cv)
    X_h = np.hstack([positive_scores(f, data.X_holdout)[1].reshape(-1, 1) for f in fitted])
    meta = make_meta_estimator(meta_name, RS, large_data=len(y_dev) > 10000)
    meta.fit(oof, y_dev)
    y_pred, scores = positive_scores(meta, X_h)
    return mis_rows(
        _holdout_frame(data), y_pred, scores,
        size=size, embedder=embedder, method="normal_stacking",
        meta_model=meta_name, experiment="—", exchange_ratio=np.nan,
    )


def run_crossfold_mis(
    data, size: str, embedder: str, meta_name: str, exchange_ratio: float, experiment: str
) -> pd.DataFrame:
    y_dev = data.development["label"].to_numpy()
    folds = allocate_folds(y_dev, n_folds=5, random_seed=RS)
    exchange = apply_cross_fold_exchange(folds, y_dev, float(exchange_ratio), RS)
    oof_folds = 2 if len(y_dev) > 10000 else 3
    print(f"  building cross-fold OOF ({oof_folds}-fold, r={exchange_ratio})...", flush=True)
    oof_mat, _names, fitted = _build_base_oof_matrix(
        data.X_dev, y_dev, exchange.base_train_idx, exchange.base_test_idx, RS, oof_folds
    )
    X_h = np.hstack([positive_scores(f, data.X_holdout)[1].reshape(-1, 1) for f in fitted])
    mt = exchange.meta_train_idx
    meta = make_meta_estimator(meta_name, RS, large_data=len(y_dev) > 10000)
    meta.fit(oof_mat[mt], y_dev[mt])
    y_pred, scores = positive_scores(meta, X_h)
    return mis_rows(
        _holdout_frame(data), y_pred, scores,
        size=size, embedder=embedder, method="cross_fold_stacking",
        meta_model=meta_name, experiment=experiment, exchange_ratio=float(exchange_ratio),
    )


def select_top_rows(best: pd.DataFrame, mode: str, top_n: int) -> pd.DataFrame:
    """Pick winning Best_Compare rows. Prefer bert over identical t5 clones."""
    df = best.copy()
    df["_pref"] = df["embedder"].map(EMB_PREF).fillna(5)
    df = df.sort_values(["f1", "accuracy", "_pref"], ascending=[False, False, True])

    if mode == "top-overall":
        # drop exact metric clones (bert/t5), then take top_n
        df["_clone"] = (
            df["size"].astype(str)
            + "|" + df["method"].astype(str)
            + "|" + df["f1"].round(8).astype(str)
            + "|" + df["accuracy"].round(8).astype(str)
        )
        df = df.drop_duplicates("_clone", keep="first")
        return df.head(top_n).drop(columns=["_pref", "_clone"])

    # top-per-size: one row per size
    picks = []
    for size, g in df.groupby("size", sort=False):
        g = g.sort_values(["f1", "accuracy", "_pref"], ascending=[False, False, True])
        picks.append(g.iloc[0])
    out = pd.DataFrame(picks).drop(columns=["_pref"], errors="ignore")
    return out.sort_values(["size"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["top-per-size", "top-overall"],
        default="top-per-size",
        help="top-per-size: one winner per 4k/67k; top-overall: global top-N by F1",
    )
    ap.add_argument("--top-n", type=int, default=1, help="for top-overall only")
    ap.add_argument("--sizes", nargs="+", default=None, help="optional size filter after selection")
    args = ap.parse_args()

    best = pd.read_excel(MASTER, sheet_name="Best_Compare_All")
    picks = select_top_rows(best, args.mode, args.top_n)
    if args.sizes:
        picks = picks[picks["size"].isin(args.sizes)]
    print("Selected top configs:", flush=True)
    print(picks.to_string(index=False), flush=True)

    all_mis: list[pd.DataFrame] = []
    for _, row in picks.iterrows():
        size, emb = str(row["size"]), str(row["embedder"])
        method = str(row["method"])
        print("=" * 72, flush=True)
        print(f"TOP export: {size}/{emb}/{method} meta={row['meta_model']}", flush=True)
        data = prepare_dataset(
            DATA_CSV,
            sample_total=4000 if size == "4k" else 0,
            holdout_fraction=0.20,
            random_seed=RS,
            embedder=emb,
            svd_dim=500,
        )
        cell_dir = OUT / f"{size}_{emb}"
        cell_dir.mkdir(parents=True, exist_ok=True)

        if method == "normal_stacking":
            mis = run_normal_mis(data, size, emb, str(row["meta_model"]))
            out_csv = cell_dir / "misclassified_top_normal.csv"
        else:
            mis = run_crossfold_mis(
                data, size, emb, str(row["meta_model"]),
                float(row["exchange_ratio"]), str(row["experiment"]),
            )
            out_csv = cell_dir / "misclassified_top_cross_fold.csv"

        mis.to_csv(out_csv, index=False)
        print(f"  misclassified: {len(mis)} / {len(data.holdout)} → {out_csv}", flush=True)
        all_mis.append(mis)

    master_path = OUT / "MISCLASSIFIED_stacking_17_top.xlsx"
    big = pd.concat(all_mis, ignore_index=True)
    with pd.ExcelWriter(master_path, engine="openpyxl") as xl:
        picks.to_excel(xl, sheet_name="Selected_Configs", index=False)
        summary = (
            big.groupby(["size", "embedder", "method", "meta_model"])
            .agg(
                n_holdout_mis=("id", "count"),
                n_unique_claims=("claim", "nunique"),
            )
            .reset_index()
        )
        # attach holdout size from accuracy
        summary = summary.merge(
            picks[["size", "embedder", "method", "accuracy", "f1"]],
            on=["size", "embedder", "method"],
            how="left",
        )
        summary["approx_holdout_n"] = (
            (summary["n_holdout_mis"] / (1.0 - summary["accuracy"])).round().astype("Int64")
        )
        summary.to_excel(xl, sheet_name="Summary_Counts", index=False)
        big.to_excel(xl, sheet_name="All_Misclassified", index=False)
        for (size, emb), g in big.groupby(["size", "embedder"]):
            g.to_excel(xl, sheet_name=f"mis_{size}_{emb}"[:31], index=False)

    print(f"\nMASTER → {master_path}", flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
