"""
Export cross-fold misclassified claims for top 4k / 67k configs
and analyze token influence via word clouds + length / token-lift stats.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from wordcloud import WordCloud

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

from cross_fold_stacking.data import prepare_dataset
from cross_fold_stacking.exchange import apply_cross_fold_exchange
from cross_fold_stacking.folds import allocate_folds

from .classifiers import make_meta_estimator, positive_scores
from .cross_fold_stack import _build_base_oof_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results_stacking_17" / "misclassified_cross_fold"
MASTER = ROOT / "results_stacking_17" / "MASTER_stacking_17.xlsx"
DATA_CSV = "/home/luk_viper/ML-Project/training_data.csv"
RS = 42

STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "been", "being", "by", "with", "as", "at", "from", "that", "this",
    "it", "its", "his", "her", "their", "who", "which", "has", "have", "had", "not",
    "but", "into", "over", "after", "before", "about", "than", "then", "also", "such",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOP and len(t) > 1]


def n_tokens(text: str) -> int:
    return len(re.findall(r"\S+", str(text)))


def pick_top_cf() -> pd.DataFrame:
    best = pd.read_excel(MASTER, sheet_name="Best_Compare_All")
    cf = best[best["method"] == "cross_fold_stacking"].copy()
    cf = cf.sort_values(["f1", "accuracy"], ascending=False)
    picks = cf.groupby("size", as_index=False).first()
    return picks.sort_values("size")


def run_cf_predictions(data, meta_name: str, exchange_ratio: float):
    y_dev = data.development["label"].to_numpy()
    folds = allocate_folds(y_dev, n_folds=5, random_seed=RS)
    exchange = apply_cross_fold_exchange(folds, y_dev, float(exchange_ratio), RS)
    oof_folds = 2 if len(y_dev) > 10000 else 3
    oof_mat, _names, fitted = _build_base_oof_matrix(
        data.X_dev, y_dev, exchange.base_train_idx, exchange.base_test_idx, RS, oof_folds
    )
    X_h = np.hstack([positive_scores(f, data.X_holdout)[1].reshape(-1, 1) for f in fitted])
    meta = make_meta_estimator(meta_name, RS, large_data=len(y_dev) > 10000)
    meta.fit(oof_mat[exchange.meta_train_idx], y_dev[exchange.meta_train_idx])
    y_pred, scores = positive_scores(meta, X_h)
    return y_pred, scores


def holdout_frame(data) -> pd.DataFrame:
    h = data.holdout.copy().reset_index(drop=True)
    if "id" not in h.columns:
        h["id"] = h.index.astype(str)
    h["true_name"] = np.where(h["label"] == 0, "factual", "non-factual")
    h["n_tokens"] = h["claim"].map(n_tokens)
    return h


def token_lift(mis_claims: list[str], ok_claims: list[str], top_n: int = 40) -> pd.DataFrame:
    mis_toks = Counter(t for c in mis_claims for t in tokenize(c))
    ok_toks = Counter(t for c in ok_claims for t in tokenize(c))
    mis_n = sum(mis_toks.values()) or 1
    ok_n = sum(ok_toks.values()) or 1
    vocab = set(mis_toks) | set(ok_toks)
    rows = []
    for t in vocab:
        p_mis = mis_toks[t] / mis_n
        p_ok = ok_toks[t] / ok_n
        rows.append(
            {
                "token": t,
                "count_mis": mis_toks[t],
                "count_ok": ok_toks[t],
                "rate_mis": p_mis,
                "rate_ok": p_ok,
                "lift_mis_over_ok": (p_mis + 1e-12) / (p_ok + 1e-12),
            }
        )
    df = pd.DataFrame(rows)
    df = df[df["count_mis"] >= 3].sort_values("lift_mis_over_ok", ascending=False)
    return df.head(top_n)


def make_wordcloud(freqs: dict[str, float], path: Path, title: str) -> None:
    if not freqs:
        return
    wc = WordCloud(
        width=1200,
        height=700,
        background_color="white",
        colormap="viridis",
        prefer_horizontal=0.9,
        max_words=120,
        collocations=False,
    ).generate_from_frequencies(freqs)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def analyze_size(size: str, row: pd.Series) -> dict:
    emb = str(row["embedder"])
    meta = str(row["meta_model"])
    ratio = float(row["exchange_ratio"])
    experiment = str(row["experiment"])
    print("=" * 72, flush=True)
    print(f"Cross-fold misclassified: {size}/{emb}/{meta}/{experiment} r={ratio}", flush=True)

    data = prepare_dataset(
        DATA_CSV,
        sample_total=4000 if size == "4k" else 0,
        holdout_fraction=0.20,
        random_seed=RS,
        embedder=emb,
        svd_dim=500,
    )
    y_pred, scores = run_cf_predictions(data, meta, ratio)
    hold = holdout_frame(data)
    hold["pred_label"] = y_pred
    hold["pred_name"] = np.where(y_pred == 0, "factual", "non-factual")
    hold["score"] = scores
    hold["correct"] = hold["label"].to_numpy() == y_pred
    hold["size"] = size
    hold["embedder"] = emb
    hold["method"] = "cross_fold_stacking"
    hold["meta_model"] = meta
    hold["experiment"] = experiment
    hold["exchange_ratio"] = ratio

    mis = hold.loc[~hold["correct"]].copy()
    ok = hold.loc[hold["correct"]].copy()

    size_dir = OUT / size
    size_dir.mkdir(parents=True, exist_ok=True)
    mis_path = size_dir / f"misclassified_cross_fold_{size}_{emb}.csv"
    all_path = size_dir / f"all_holdout_cross_fold_{size}_{emb}.csv"
    cols = [
        "size", "embedder", "method", "meta_model", "experiment", "exchange_ratio",
        "id", "claim", "true_name", "pred_name", "label", "pred_label", "score", "n_tokens",
    ]
    mis[cols].to_csv(mis_path, index=False)
    hold[cols + ["correct"]].to_csv(all_path, index=False)
    print(f"  misclassified {len(mis)}/{len(hold)} → {mis_path}", flush=True)

    # length stats
    u = stats.mannwhitneyu(mis["n_tokens"], ok["n_tokens"], alternative="two-sided")
    bins = [0, 5, 10, 15, 20, 10_000]
    labels = ["1-5", "6-10", "11-15", "16-20", "21+"]
    hold["len_bin"] = pd.cut(hold["n_tokens"], bins=bins, labels=labels, right=True)
    err_by_len = (
        hold.groupby("len_bin", observed=False)
        .agg(n=("correct", "size"), error_rate=("correct", lambda s: 1.0 - s.mean()))
        .reset_index()
    )

    # token lift + wordclouds
    lift = token_lift(mis["claim"].tolist(), ok["claim"].tolist(), top_n=50)
    lift_path = size_dir / f"token_lift_mis_vs_ok_{size}.csv"
    lift.to_csv(lift_path, index=False)

    mis_freq = Counter(t for c in mis["claim"] for t in tokenize(c))
    ok_freq = Counter(t for c in ok["claim"] for t in tokenize(c))
    # relative emphasis: tokens more common in misclassified
    rel = {
        t: (mis_freq[t] / max(sum(mis_freq.values()), 1))
        / max(ok_freq.get(t, 0) / max(sum(ok_freq.values()), 1), 1e-6)
        for t in mis_freq
        if mis_freq[t] >= 3
    }
    make_wordcloud(
        dict(mis_freq.most_common(150)),
        size_dir / f"wordcloud_misclassified_{size}.png",
        f"{size} cross-fold misclassified tokens",
    )
    make_wordcloud(
        rel,
        size_dir / f"wordcloud_lift_mis_over_ok_{size}.png",
        f"{size} tokens enriched in misclassified (lift)",
    )
    make_wordcloud(
        dict(ok_freq.most_common(150)),
        size_dir / f"wordcloud_correct_{size}.png",
        f"{size} cross-fold correctly classified tokens",
    )

    # length histogram figure
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(err_by_len["len_bin"].astype(str), err_by_len["error_rate"], color="#3b6ea5")
    ax.set_ylabel("Holdout error rate")
    ax.set_xlabel("Claim length (word tokens)")
    ax.set_title(f"{size} cross-fold: error rate by claim length")
    for i, r in err_by_len.iterrows():
        ax.text(i, r["error_rate"] + 0.01, f"n={int(r['n'])}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(size_dir / f"error_rate_by_length_{size}.png", dpi=140)
    plt.close(fig)

    summary = {
        "size": size,
        "embedder": emb,
        "meta_model": meta,
        "experiment": experiment,
        "exchange_ratio": ratio,
        "n_holdout": len(hold),
        "n_misclassified": len(mis),
        "error_rate": len(mis) / len(hold),
        "mean_tokens_mis": float(mis["n_tokens"].mean()),
        "mean_tokens_ok": float(ok["n_tokens"].mean()),
        "median_tokens_mis": float(mis["n_tokens"].median()),
        "median_tokens_ok": float(ok["n_tokens"].median()),
        "mannwhitney_u": float(u.statistic),
        "mannwhitney_p": float(u.pvalue),
        "short_le10_error_rate": float(1.0 - hold.loc[hold["n_tokens"] <= 10, "correct"].mean()),
        "long_gt10_error_rate": float(1.0 - hold.loc[hold["n_tokens"] > 10, "correct"].mean()),
        "mis_csv": str(mis_path),
        "lift_csv": str(lift_path),
    }
    err_by_len.to_csv(size_dir / f"error_by_length_{size}.csv", index=False)
    return summary, mis, lift, err_by_len


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    picks = pick_top_cf()
    print("Top cross-fold configs (by F1):", flush=True)
    print(picks.to_string(index=False), flush=True)

    summaries = []
    excel_frames = {}
    for _, row in picks.iterrows():
        summary, mis, lift, err_by_len = analyze_size(str(row["size"]), row)
        summaries.append(summary)
        excel_frames[f"mis_{row['size']}"] = mis[
            [
                "id", "claim", "true_name", "pred_name", "n_tokens", "score",
                "embedder", "meta_model", "experiment",
            ]
        ]
        excel_frames[f"lift_{row['size']}"] = lift
        excel_frames[f"len_{row['size']}"] = err_by_len

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(OUT / "summary_token_influence.csv", index=False)
    with pd.ExcelWriter(OUT / "MISCLASSIFIED_cross_fold_4k_67k.xlsx", engine="openpyxl") as xl:
        summary_df.to_excel(xl, sheet_name="Summary", index=False)
        picks.to_excel(xl, sheet_name="Configs", index=False)
        for name, df in excel_frames.items():
            df.to_excel(xl, sheet_name=name[:31], index=False)

    print("\nSUMMARY", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
