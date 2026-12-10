"""
Generate 23CSE301-required analysis artifacts from authentic project data:
  - EDA / preprocessing summaries
  - Class separability (PCA/SVD 2D)
  - Dimensionality (explained variance) + component correlation
  - SHAP explainability on a saved demo Logistic Regression (TF-IDF@500, 4k)
  - Small data sample + source note
  - Pickled demo model for presentation

All numbers come from the same FEVER CSV / balancing rules as the main pipeline.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = Path("/home/luk_viper/ML-Project/training_data.csv")
if not DATA_CSV.exists():
    DATA_CSV = ROOT / "Paper" / "project" / "converted_dataset.csv"

OUT = ROOT / "results_stacking_17" / "course_package"
FIG = ROOT / "docs" / "figures" / "course"
PKG = ROOT / "docs" / "submission_package"
RS = 42
STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "been", "being", "by", "with", "as", "at", "from", "that", "this",
    "it", "its", "his", "her", "their", "who", "which", "has", "have", "had", "not",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOP and len(t) > 1]


def load_balanced(sample_total: int = 4000) -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, usecols=["id", "claim", "verifiable"])
    df = df.drop_duplicates(subset="claim").dropna(subset=["claim"])
    df["claim"] = df["claim"].astype(str).str.strip()
    df = df[df["claim"] != ""].copy()
    per = min(int(df["verifiable"].value_counts().min()), sample_total // 2)
    bal = (
        df.groupby("verifiable", group_keys=False)
        .sample(n=per, random_state=RS)
        .reset_index(drop=True)
    )
    bal["label"] = (bal["verifiable"] == "non-factual").astype(int)
    bal["n_tokens"] = bal["claim"].str.split().str.len()
    return bal


def eda(df: pd.DataFrame, raw_path: Path) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(raw_path, usecols=["id", "claim", "verifiable"])
    raw_n = len(raw)
    raw_unique = raw.drop_duplicates(subset="claim").shape[0]
    raw_counts = raw["verifiable"].value_counts().to_dict()

    # class balance figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    raw["verifiable"].value_counts().plot(kind="bar", ax=axes[0], color=["#2c7fb8", "#f03b20"])
    axes[0].set_title("Raw FEVER train label counts")
    axes[0].set_ylabel("Count")
    df["verifiable"].value_counts().plot(kind="bar", ax=axes[1], color=["#2c7fb8", "#f03b20"])
    axes[1].set_title("Balanced 4k subset")
    fig.tight_layout()
    fig.savefig(FIG / "eda_class_balance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # length by class
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, color in [("factual", "#2c7fb8"), ("non-factual", "#f03b20")]:
        ax.hist(df.loc[df["verifiable"] == name, "n_tokens"], bins=30, alpha=0.55, label=name, color=color)
    ax.set_xlabel("Claim length (word tokens)")
    ax.set_ylabel("Count")
    ax.set_title("4k balanced: claim length by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "eda_length_by_class.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # top tokens per class
    rows = []
    for name in ["factual", "non-factual"]:
        c = Counter(t for claim in df.loc[df["verifiable"] == name, "claim"] for t in tokenize(claim))
        for tok, cnt in c.most_common(25):
            rows.append({"class": name, "token": tok, "count": cnt})
    tok_df = pd.DataFrame(rows)
    tok_df.to_csv(OUT / "eda_top_tokens_by_class_4k.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ["factual", "non-factual"]):
        sub = tok_df[tok_df["class"] == name].head(15)
        ax.barh(sub["token"][::-1], sub["count"][::-1], color="#3b6ea5")
        ax.set_title(f"Top tokens: {name}")
    fig.tight_layout()
    fig.savefig(FIG / "eda_top_tokens_by_class.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "raw_rows": int(raw_n),
        "raw_unique_claims": int(raw_unique),
        "raw_label_counts": {str(k): int(v) for k, v in raw_counts.items()},
        "balanced_4k_total": int(len(df)),
        "balanced_per_class": int(df["verifiable"].value_counts().iloc[0]),
        "mean_tokens_factual": float(df.loc[df["label"] == 0, "n_tokens"].mean()),
        "mean_tokens_nonfactual": float(df.loc[df["label"] == 1, "n_tokens"].mean()),
        "median_tokens_factual": float(df.loc[df["label"] == 0, "n_tokens"].median()),
        "median_tokens_nonfactual": float(df.loc[df["label"] == 1, "n_tokens"].median()),
        "preprocessing": [
            "Drop duplicate claims",
            "Drop empty claims",
            "Map factual=Supported∪Refuted (verifiable column), non-factual=NEI",
            "Balance by undersampling majority class (seed 42)",
            "Stratified 80/20 development/holdout split",
            "TF-IDF 1-2 grams → TruncatedSVD 500 → StandardScaler (fit on development only)",
        ],
    }
    with open(OUT / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def dimensionality_and_separability(df: pd.DataFrame) -> dict:
    texts = df["claim"].tolist()
    y = df["label"].to_numpy()
    # Fit TF-IDF + SVD like the project (on all 4k for visualization; note: demo only)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X_sparse = tfidf.fit_transform(texts)
    svd = TruncatedSVD(n_components=500, random_state=RS)
    X500 = svd.fit_transform(X_sparse)
    scaler = StandardScaler()
    X500s = scaler.fit_transform(X500)

    # explained variance curve
    cum = np.cumsum(svd.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(cum) + 1), cum, color="#2c7fb8")
    ax.axhline(0.9, color="gray", ls="--", lw=1, label="90% variance")
    ax.set_xlabel("Number of SVD components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("TF–IDF TruncatedSVD dimensionality (4k)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "dim_svd_explained_variance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    n90 = int(np.searchsorted(cum, 0.9) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)

    # PCA on first 50 SVD dims for 2D plot + correlation of top components
    pca2 = PCA(n_components=2, random_state=RS)
    X2 = pca2.fit_transform(X500s[:, :50])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for lab, name, color in [(0, "factual", "#2c7fb8"), (1, "non-factual", "#f03b20")]:
        m = y == lab
        ax.scatter(X2[m, 0], X2[m, 1], s=12, alpha=0.45, label=name, color=color)
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% of 50-D)")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% of 50-D)")
    ax.set_title("Class separability: PCA of top-50 SVD features (4k)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "separability_pca2d.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    sil = float(silhouette_score(X2, y))

    # correlation among first 12 SVD components
    topk = 12
    corr = np.corrcoef(X500s[:, :topk].T)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        ax=ax,
        cmap="coolwarm",
        center=0,
        xticklabels=[f"SVD{i+1}" for i in range(topk)],
        yticklabels=[f"SVD{i+1}" for i in range(topk)],
        square=True,
    )
    ax.set_title("Correlation among first 12 SVD components (4k)")
    fig.tight_layout()
    fig.savefig(FIG / "dim_svd_correlation_heatmap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # LDA 1D projection for separability
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    lda = LinearDiscriminantAnalysis(n_components=1)
    Xlda = lda.fit_transform(X500s, y).ravel()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(Xlda[y == 0], bins=40, alpha=0.55, label="factual", color="#2c7fb8")
    ax.hist(Xlda[y == 1], bins=40, alpha=0.55, label="non-factual", color="#f03b20")
    ax.set_xlabel("LDA projection")
    ax.set_ylabel("Count")
    ax.set_title("Class separability: LDA 1D projection (TF–IDF@500, 4k)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "separability_lda1d.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Fisher-ish ratio on LDA axis
    mu0, mu1 = Xlda[y == 0].mean(), Xlda[y == 1].mean()
    v0, v1 = Xlda[y == 0].var(ddof=1), Xlda[y == 1].var(ddof=1)
    fisher = float((mu0 - mu1) ** 2 / (v0 + v1))

    out = {
        "svd_dim": 500,
        "cum_var_at_500": float(cum[-1]),
        "components_for_90pct": n90,
        "components_for_95pct": n95,
        "pca2_var_ratio": [float(x) for x in pca2.explained_variance_ratio_],
        "silhouette_pca2": sil,
        "lda_fisher_ratio": fisher,
        "mean_abs_corr_offdiag_svd12": float(
            np.mean(np.abs(corr[np.triu_indices_from(corr, k=1)]))
        ),
    }
    with open(OUT / "dimensionality_separability.json", "w") as f:
        json.dump(out, f, indent=2)
    return out, X500s, y, tfidf, svd, scaler


def train_demo_and_shap(df: pd.DataFrame) -> dict:
    """Train LR on TF-IDF sparse (for interpretable SHAP) + save SVD pipeline pickle."""
    X_text = df["claim"].to_numpy()
    y = df["label"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(
        X_text, y, test_size=0.20, random_state=RS, stratify=y
    )
    # Also make an inner val split from train
    Xtr2, Xval, ytr2, yval = train_test_split(
        Xtr, ytr, test_size=0.20, random_state=RS, stratify=ytr
    )

    # Sparse TF-IDF LR (explainable)
    pipe_sparse = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=RS)),
        ]
    )
    pipe_sparse.fit(Xtr2, ytr2)
    pred_tr = pipe_sparse.predict(Xtr2)
    pred_val = pipe_sparse.predict(Xval)
    pred_te = pipe_sparse.predict(Xte)
    proba_te = pipe_sparse.predict_proba(Xte)[:, 1]

    metrics = {
        "model": "LogisticRegression on TF-IDF (max_features=8000, 1-2 grams)",
        "n_train": int(len(Xtr2)),
        "n_val": int(len(Xval)),
        "n_test": int(len(Xte)),
        "train_accuracy": float(accuracy_score(ytr2, pred_tr)),
        "val_accuracy": float(accuracy_score(yval, pred_val)),
        "test_accuracy": float(accuracy_score(yte, pred_te)),
        "test_f1_macro": float(f1_score(yte, pred_te, average="macro")),
        "test_roc_auc": float(roc_auc_score(yte, proba_te)),
        "classification_report_test": classification_report(
            yte, pred_te, target_names=["factual", "non-factual"], digits=4, output_dict=True
        ),
    }

    # Project-style SVD@500 LR for demo pickle (matches pipeline dim)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    svd = TruncatedSVD(n_components=500, random_state=RS)
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=2000, random_state=RS)
    Xtr_s = scaler.fit_transform(svd.fit_transform(tfidf.fit_transform(Xtr2)))
    Xval_s = scaler.transform(svd.transform(tfidf.transform(Xval)))
    Xte_s = scaler.transform(svd.transform(tfidf.transform(Xte)))
    clf.fit(Xtr_s, ytr2)
    metrics["svd500_train_accuracy"] = float(accuracy_score(ytr2, clf.predict(Xtr_s)))
    metrics["svd500_val_accuracy"] = float(accuracy_score(yval, clf.predict(Xval_s)))
    metrics["svd500_test_accuracy"] = float(accuracy_score(yte, clf.predict(Xte_s)))
    metrics["svd500_test_f1_macro"] = float(f1_score(yte, clf.predict(Xte_s), average="macro"))
    metrics["svd500_test_roc_auc"] = float(roc_auc_score(yte, clf.predict_proba(Xte_s)[:, 1]))

    demo_dir = PKG / "models"
    demo_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "tfidf": tfidf,
        "svd": svd,
        "scaler": scaler,
        "clf": clf,
        "label_map": {0: "factual", 1: "non-factual"},
        "metrics": metrics,
    }
    joblib.dump(bundle, demo_dir / "demo_tfidf_svd500_logreg_4k.joblib")
    joblib.dump(pipe_sparse, demo_dir / "demo_tfidf_sparse_logreg_4k.joblib")

    # SHAP on sparse LR using LinearExplainer
    vectorizer = pipe_sparse.named_steps["tfidf"]
    lr = pipe_sparse.named_steps["clf"]
    Xte_sp = vectorizer.transform(Xte)
    # background: 100 training rows
    Xbg = vectorizer.transform(Xtr2[:100])
    explainer = shap.LinearExplainer(lr, Xbg, feature_perturbation="interventional")
    shap_values = explainer.shap_values(Xte_sp)
    # shap_values may be list for binary in older shap; handle both
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    feature_names = np.array(vectorizer.get_feature_names_out())
    mean_abs = np.asarray(np.abs(sv).mean(axis=0)).ravel()
    top_idx = np.argsort(mean_abs)[::-1][:25]
    top_df = pd.DataFrame(
        {
            "feature": feature_names[top_idx],
            "mean_abs_shap": mean_abs[top_idx],
            "coef": lr.coef_.ravel()[top_idx],
        }
    )
    top_df.to_csv(OUT / "shap_top_features_4k.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_df["feature"][::-1], top_df["mean_abs_shap"][::-1], color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP| on holdout")
    ax.set_title("SHAP: top features (sparse TF–IDF Logistic Regression, 4k)")
    fig.tight_layout()
    fig.savefig(FIG / "shap_top_features.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # beeswarm-like summary via shap.summary_plot saved
    plt.figure()
    shap.summary_plot(
        sv,
        Xte_sp,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(FIG / "shap_summary.png", dpi=140, bbox_inches="tight")
    plt.close()

    # single instance force-style bar
    i = 0
    row = np.asarray(sv[i]).ravel()
    top_i = np.argsort(np.abs(row))[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#f03b20" if row[j] > 0 else "#2c7fb8" for j in top_i[::-1]]
    ax.barh(feature_names[top_i][::-1], row[top_i][::-1], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP value (→ non-factual if positive)")
    ax.set_title(f"SHAP local explanation — test claim #{i}\n{str(Xte[i])[:90]}...")
    fig.tight_layout()
    fig.savefig(FIG / "shap_local_example.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    with open(OUT / "demo_model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def write_data_sample_and_source(df: pd.DataFrame) -> None:
    data_dir = PKG / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # small sample for Teams if needed (raw is 22MB < 50MB, but still provide sample)
    sample = df.sample(n=min(200, len(df)), random_state=RS)[["id", "verifiable", "claim"]]
    sample.to_csv(data_dir / "fever_balanced_4k_sample_200.csv", index=False)
    # also export full balanced 4k (small)
    df[["id", "verifiable", "claim", "label"]].to_csv(data_dir / "fever_balanced_4k.csv", index=False)
    (data_dir / "DATA_SOURCE.md").write_text(
        """# Data Source

## Primary dataset
- **Name:** FEVER (Fact Extraction and VERification) — training split
- **Paper:** Thorne et al., *FEVER: a Large-scale Dataset for Fact Extraction and VERification*, NAACL-HLT 2018
- **Official site:** https://fever.ai/
- **Paper link:** https://aclanthology.org/N18-1074/
- **Local file used:** `/home/luk_viper/ML-Project/training_data.csv` (also mirrored as `Paper/project/converted_dataset.csv`)
- **Size:** ~22 MB CSV (under 50 MB; full file can be submitted). Sample CSV included for convenience.
- **License / terms:** Follow FEVER dataset terms on fever.ai

## Project label mapping
- `factual` = Supported ∪ Refuted (verifiable column value `factual` in project CSV)
- `non-factual` = NotEnoughInfo (`non-factual` in project CSV)

## Balanced experiment sizes
- 4k: 2,000 factual + 2,000 non-factual (seed 42)
- 67k: 33,567 + 33,567 (full balanced under majority-class cap)
"""
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PKG.mkdir(parents=True, exist_ok=True)

    print("Loading balanced 4k...", flush=True)
    df = load_balanced(4000)
    print("EDA...", flush=True)
    eda_sum = eda(df, DATA_CSV)
    print("Dimensionality + separability...", flush=True)
    dim_sum, *_ = dimensionality_and_separability(df)
    print("Demo model + SHAP...", flush=True)
    metrics = train_demo_and_shap(df)
    print("Data sample...", flush=True)
    write_data_sample_and_source(df)

    print(json.dumps({"eda": eda_sum, "dim": dim_sum, "metrics_keys": list(metrics)}, indent=2, default=str))
    print("Wrote", OUT)
    print("Figures", FIG)
    print("Package", PKG)


if __name__ == "__main__":
    main()
