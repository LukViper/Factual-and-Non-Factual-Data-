#!/usr/bin/env python3
"""Interactive Streamlit Demo for 23CSE301 Term Project: FEVER Claim Verification."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Paths
PKG_DIR = Path(__file__).resolve().parent
DOCS_DIR = PKG_DIR.parent
REPO_DIR = DOCS_DIR.parent

SPARSE_MODEL_PATH = PKG_DIR / "models" / "demo_tfidf_sparse_logreg_4k.joblib"
SHAP_BG_4K_PATH = PKG_DIR / "models" / "demo_shap_bg_4k.joblib"
SPARSE_67K_MODEL_PATH = PKG_DIR / "models" / "demo_tfidf_sparse_logreg_67k.joblib"
SVD_MODEL_PATH = PKG_DIR / "models" / "demo_tfidf_svd500_logreg_4k.joblib"
SAMPLE_CSV_PATH = PKG_DIR / "data" / "fever_balanced_4k_sample_200.csv"
METRICS_JSON_PATH = REPO_DIR / "results_stacking_17" / "course_package" / "demo_model_metrics.json"

STATS_DIR = REPO_DIR / "results_stacking_17" / "statistical_validation"
BEST_CONFIGS_CSV = STATS_DIR / "best_configs_with_tests.csv"
NORMAL_VS_CF_CSV = STATS_DIR / "normal_vs_crossfold_ztests.csv"
STATS_4K_JSON = STATS_DIR / "4k" / "stats_4k.json"
STATS_67K_JSON = STATS_DIR / "67k" / "stats_67k.json"

HOLDOUT_4K_CSV = (
    REPO_DIR / "results_stacking_17" / "misclassified_cross_fold" / "4k" / "all_holdout_cross_fold_4k_t5.csv"
)
HOLDOUT_67K_CSV = (
    REPO_DIR / "results_stacking_17" / "misclassified_cross_fold" / "67k" / "all_holdout_cross_fold_67k_t5.csv"
)

COURSE_FIG_DIR = DOCS_DIR / "figures" / "course"
STATS_4K_FIG_DIR = DOCS_DIR / "figures" / "stats" / "4k"
STATS_67K_FIG_DIR = DOCS_DIR / "figures" / "stats" / "67k"


st.set_page_config(
    page_title="FEVER Claim Verification — 23CSE301",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_models():
    sparse_pipe = joblib.load(SPARSE_MODEL_PATH)
    svd_bundle = joblib.load(SVD_MODEL_PATH)
    return sparse_pipe, svd_bundle


@st.cache_resource
def load_shap_models():
    pipe_4k = joblib.load(SPARSE_MODEL_PATH)
    bg_4k = joblib.load(SHAP_BG_4K_PATH) if SHAP_BG_4K_PATH.exists() else None
    bundle_67k = joblib.load(SPARSE_67K_MODEL_PATH) if SPARSE_67K_MODEL_PATH.exists() else None
    return pipe_4k, bg_4k, bundle_67k


def compute_linear_shap(pipe, mean_x: np.ndarray, base_value: float, claim: str):
    """Exact LinearSHAP for independent TF-IDF features: phi_i = w_i * (x_i - E[x_i])."""
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = tfidf.transform([claim])
    pred = int(clf.predict(X)[0])
    proba = clf.predict_proba(X)[0]
    log_odds = float(clf.decision_function(X)[0])

    feature_names = np.array(tfidf.get_feature_names_out())
    w = clf.coef_[0]
    x_dense = X.toarray().ravel()
    shap_vals = w * (x_dense - mean_x)

    nz_indices = X.nonzero()[1]
    rows = []
    for idx in nz_indices:
        phi = float(shap_vals[idx])
        rows.append(
            {
                "word / n-gram": str(feature_names[idx]),
                "tfidf": float(x_dense[idx]),
                "model_weight": float(w[idx]),
                "shap_value": phi,
                "direction": "NON-FACTUAL (+)" if phi > 0 else "FACTUAL (-)",
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.reindex(df["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "pred": pred,
        "p_factual": float(proba[0]),
        "p_nonfactual": float(proba[1]),
        "base_value": float(base_value),
        "log_odds": log_odds,
        "shap_df": df,
    }


def render_highlighted_claim(claim: str, shap_df: pd.DataFrame) -> str:
    """Highlight each word in the claim by its SHAP contribution (green=factual, red=non-factual)."""
    if shap_df.empty:
        return f"<div style='padding:10px;border-radius:8px;background:#1e2129;'>{html.escape(claim)}</div>"

    token_scores: dict[str, float] = {}
    for _, row in shap_df.iterrows():
        tok = str(row["word / n-gram"]).lower()
        phi = float(row["shap_value"])
        parts = tok.split()
        # Distribute bigram SHAP equally across its constituent words, sum with unigram SHAP
        share = phi / len(parts)
        for p in parts:
            token_scores[p] = token_scores.get(p, 0.0) + share

    max_abs = max((abs(v) for v in token_scores.values()), default=1e-6) or 1e-6
    pieces = re.findall(r"\w+|[^\w\s]+|\s+", claim)
    html_parts = []
    for piece in pieces:
        key = piece.lower()
        if key in token_scores:
            val = token_scores[key]
            alpha = min(0.75, 0.18 + 0.57 * (abs(val) / max_abs))
            bg = f"rgba(220, 53, 69, {alpha:.2f})" if val > 0 else f"rgba(40, 167, 69, {alpha:.2f})"
            tip = f"SHAP: {val:+.4f} ({'Non-Factual' if val > 0 else 'Factual'})"
            html_parts.append(
                f"<span title='{tip}' style='background:{bg};padding:2px 5px;border-radius:4px;"
                f"color:#ffffff;font-weight:500;'>{html.escape(piece)}</span>"
            )
        else:
            html_parts.append(html.escape(piece))
    return (
        "<div style='padding:12px 14px;border-radius:8px;background:#1a1d24;"
        "line-height:2.0;font-size:1.05rem;'>"
        + "".join(html_parts)
        + "</div>"
    )


@st.cache_data
def load_sample_data():
    if SAMPLE_CSV_PATH.exists():
        return pd.read_csv(SAMPLE_CSV_PATH)
    return pd.DataFrame(columns=["id", "verifiable", "claim"])


@st.cache_data
def load_metrics():
    if METRICS_JSON_PATH.exists():
        return json.loads(METRICS_JSON_PATH.read_text())
    return {}


@st.cache_data
def load_stacking_tables():
    best_df = pd.read_csv(BEST_CONFIGS_CSV) if BEST_CONFIGS_CSV.exists() else pd.DataFrame()
    ztest_df = pd.read_csv(NORMAL_VS_CF_CSV) if NORMAL_VS_CF_CSV.exists() else pd.DataFrame()
    return best_df, ztest_df


@st.cache_data
def load_stats_json(size: str):
    path = STATS_4K_JSON if size == "4k" else STATS_67K_JSON
    if path.exists():
        return json.loads(path.read_text())
    return {}


@st.cache_data
def load_holdout_predictions(size: str):
    path = HOLDOUT_4K_CSV if size == "4k" else HOLDOUT_67K_CSV
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def predict_sparse_with_contributions(pipe, claim: str):
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = tfidf.transform([claim])
    pred = int(clf.predict(X)[0])
    proba = clf.predict_proba(X)[0]

    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]
    nz_indices = X.nonzero()[1]

    contribs = []
    for idx in nz_indices:
        val = float(X[0, idx])
        weight = float(coefs[idx])
        contribs.append(
            {
                "token": feature_names[idx],
                "tfidf": val,
                "weight": weight,
                "contribution": val * weight,
            }
        )
    contribs_df = pd.DataFrame(contribs)
    if not contribs_df.empty:
        contribs_df = contribs_df.reindex(
            contribs_df["contribution"].abs().sort_values(ascending=False).index
        )
    return pred, float(proba[0]), float(proba[1]), contribs_df


def predict_svd(bundle, claim: str):
    X = bundle["scaler"].transform(
        bundle["svd"].transform(bundle["tfidf"].transform([claim]))
    )
    pred = int(bundle["clf"].predict(X)[0])
    proba = bundle["clf"].predict_proba(X)[0]
    return pred, float(proba[0]), float(proba[1])


def show_image_if_exists(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure not found: `{path.name}`")


# Sidebar
with st.sidebar:
    st.title("23CSE301 Term Project")
    st.markdown("**FEVER Factual vs. Non-Factual Claim Classification**")
    st.divider()
    st.markdown(
        """
**Faculty Guide:**  
Dr. Debanjali Bhattacharya

**Team Members:**
- Shasank Dahal (`BL.SC.U4CSE24257`)
- B Sai Harshavardhan (`BL.SC.U4CSE24206`)
- Velagapudi Ruthvika (`BL.SC.U4CSE24255`)
        """
    )
    st.divider()
    st.markdown("**Best Stacking Results (Sentence-T5):**")
    st.metric("67k Normal Stacking", "66.57%", "ROC-AUC: 0.7256")
    st.metric("67k Cross-Fold Stacking", "66.25%", "ROC-AUC: 0.7222")
    st.metric("4k Normal Stacking (BERT)", "63.75%", "ROC-AUC: 0.6936")
    st.metric("4k Cross-Fold Stacking (BERT)", "63.50%", "ROC-AUC: 0.6922")


# Header
st.title("🔍 FEVER Claim Verification")
st.caption(
    "Factual vs. non-factual claim classification across 4k & 67k datasets, Normal vs. Cross-Fold Stacking "
    "across 5 embedders, real-time claim inference with token-level explainability, EDA/separability, SHAP, and statistical validation."
)

tab_demo, tab_stacking, tab_stats, tab_eda, tab_shap = st.tabs(
    [
        "🚀 Claim Classifier",
        "🏆 Stacking: 4k vs 67k (Normal & Cross-Fold)",
        "📈 Statistical Validation (4k & 67k)",
        "📊 EDA & Class Separability",
        "🧠 Explainability (SHAP)",
    ]
)

# ==============================================================================
# TAB 1: LIVE CLAIM DEMO
# ==============================================================================
with tab_demo:
    sparse_pipe, svd_bundle = load_models()
    sample_df = load_sample_data()
    metrics = load_metrics()
    label_map = svd_bundle.get("label_map", {0: "factual", 1: "non-factual"})

    col_input, col_examples = st.columns([2, 1])

    with col_examples:
        st.subheader("Quick Test Claims")
        if st.button("🎲 Load Random FEVER Claim", use_container_width=True):
            if not sample_df.empty:
                row = sample_df.sample(1).iloc[0]
                st.session_state["claim_input"] = row["claim"]
                st.session_state["true_label"] = row["verifiable"]

        preset_claims = [
            ("Kurupt is a priest.", "Custom example"),
            ("The Moon is made of cheese.", "Custom example"),
            (
                "Jeff Goldblum has received nominations for anything except an Emmy.",
                "FEVER (factual)",
            ),
            (
                "Underworld is about political corruption.",
                "FEVER (non-factual)",
            ),
        ]
        for text, tag in preset_claims:
            if st.button(f"Try: {text[:42]}...", key=f"preset_{text}", use_container_width=True):
                st.session_state["claim_input"] = text
                st.session_state["true_label"] = (
                    "factual"
                    if "(factual)" in tag
                    else ("non-factual" if "(non-factual)" in tag else None)
                )

    with col_input:
        st.subheader("Enter a Claim to Verify (Live TF-IDF Models)")
        claim_text = st.text_area(
            "Claim text",
            value=st.session_state.get("claim_input", "Kurupt is a priest."),
            height=110,
            label_visibility="collapsed",
        )
        true_label = st.session_state.get("true_label", None)
        if true_label:
            st.info(f"**Ground-truth FEVER label:** `{true_label}`")

    if claim_text.strip():
        pred_s, p_fact_s, p_non_s, contribs_df = predict_sparse_with_contributions(
            sparse_pipe, claim_text
        )
        pred_d, p_fact_d, p_non_d = predict_svd(svd_bundle, claim_text)

        st.divider()
        st.subheader("Model Predictions (TF-IDF & TruncatedSVD Baselines)")
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### 1. TF-IDF (8k n-grams) + Logistic Regression")
            if pred_s == 0:
                st.success(f"**Prediction: FACTUAL** (Confidence: {p_fact_s:.1%})")
            else:
                st.error(f"**Prediction: NON-FACTUAL** (Confidence: {p_non_s:.1%})")
            st.progress(p_non_s, text=f"P(non-factual) = {p_non_s:.4f}  |  P(factual) = {p_fact_s:.4f}")
            if metrics:
                st.caption(
                    f"Test Acc: {metrics.get('test_accuracy', 0):.2%} | "
                    f"Macro-F1: {metrics.get('test_f1_macro', 0):.4f} | "
                    f"ROC-AUC: {metrics.get('test_roc_auc', 0):.4f}"
                )

        with c2:
            st.markdown("#### 2. TF-IDF + TruncatedSVD (500d) + Logistic Regression")
            if pred_d == 0:
                st.success(f"**Prediction: FACTUAL** (Confidence: {p_fact_d:.1%})")
            else:
                st.error(f"**Prediction: NON-FACTUAL** (Confidence: {p_non_d:.1%})")
            st.progress(p_non_d, text=f"P(non-factual) = {p_non_d:.4f}  |  P(factual) = {p_fact_d:.4f}")
            if metrics:
                st.caption(
                    f"Test Acc: {metrics.get('svd500_test_accuracy', 0):.2%} | "
                    f"Macro-F1: {metrics.get('svd500_test_f1_macro', 0):.4f} | "
                    f"ROC-AUC: {metrics.get('svd500_test_roc_auc', 0):.4f}"
                )

        st.divider()
        st.subheader("Live Token-Level Explanation (Linear Log-Odds Contributions)")
        if contribs_df.empty:
            st.warning("No vocabulary tokens matched this claim in the TF-IDF vectorizer.")
        else:
            top_k = contribs_df.head(12).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, max(2.8, 0.35 * len(top_k))))
            colors = ["#d9534f" if v > 0 else "#2e8b57" for v in top_k["contribution"]]
            ax.barh(top_k["token"], top_k["contribution"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Log-odds contribution  (← Factual  |  Non-Factual →)")
            ax.set_title("Top Contributing Words / Bigrams in This Claim")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            with st.expander("View exact token weights table"):
                st.dataframe(contribs_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🔎 Explore Real Stacking Holdout Predictions (Sentence-T5 Cross-Fold)")
    hc1, hc2, hc3 = st.columns([1, 1, 2])
    with hc1:
        holdout_size = st.radio("Dataset", ["67k", "4k"], horizontal=True, key="holdout_size_explorer")
    with hc2:
        outcome_filter = st.selectbox("Filter", ["All", "Correct Only", "Misclassified Only"])
    with hc3:
        search_q = st.text_input("Search claim text (optional)", placeholder="e.g. film, president, album...")

    hdf = load_holdout_predictions(holdout_size)
    if not hdf.empty:
        view = hdf.copy()
        if outcome_filter == "Correct Only":
            view = view[view["correct"] == True]
        elif outcome_filter == "Misclassified Only":
            view = view[view["correct"] == False]
        if search_q.strip():
            view = view[view["claim"].str.contains(search_q.strip(), case=False, na=False)]

        st.caption(f"Showing up to 25 of {len(view):,} matching {holdout_size} holdout claims.")
        display_cols = ["id", "claim", "true_name", "pred_name", "score", "correct", "meta_model", "experiment"]
        st.dataframe(
            view[[c for c in display_cols if c in view.columns]].head(25),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 2: STACKING COMPARISON (4k vs 67k, NORMAL vs CROSS-FOLD)
# ==============================================================================
with tab_stacking:
    st.subheader("Stacking Ensemble Benchmark: 4k vs 67k × Normal vs Cross-Fold")
    best_df, ztest_df = load_stacking_tables()

    if best_df.empty:
        st.warning("Could not find `best_configs_with_tests.csv`.")
    else:
        f1, f2, f3 = st.columns(3)
        with f1:
            size_sel = st.multiselect("Dataset Size", ["4k", "67k"], default=["4k", "67k"])
        with f2:
            method_sel = st.multiselect(
                "Stacking Method",
                ["normal_stacking", "cross_fold_stacking"],
                default=["normal_stacking", "cross_fold_stacking"],
                format_func=lambda x: "Normal Stacking" if x == "normal_stacking" else "Cross-Fold Stacking",
            )
        with f3:
            metric_sel = st.selectbox("Chart Metric", ["accuracy", "roc_auc", "f1"], format_func=str.upper)

        filtered = best_df[best_df["size"].isin(size_sel) & best_df["method"].isin(method_sel)].copy()

        # Grouped bar charts: 4k and 67k side by side
        chart_cols = st.columns(len(size_sel) if size_sel else 1)
        for idx, sz in enumerate(size_sel):
            sub = filtered[filtered["size"] == sz]
            with chart_cols[idx]:
                st.markdown(f"#### {sz.upper()} Dataset — {metric_sel.upper()} by Embedder")
                embedders = ["t5", "bert", "roberta", "minilm", "tfidf"]
                x = np.arange(len(embedders))
                width = 0.36

                fig, ax = plt.subplots(figsize=(6.5, 4.0))
                if "normal_stacking" in method_sel:
                    vals_n = [
                        float(sub[(sub["embedder"] == e) & (sub["method"] == "normal_stacking")][metric_sel].iloc[0])
                        if not sub[(sub["embedder"] == e) & (sub["method"] == "normal_stacking")].empty
                        else 0.0
                        for e in embedders
                    ]
                    bars_n = ax.bar(x - width / 2, vals_n, width, label="Normal Stacking", color="#2b6cb0")
                    for b in bars_n:
                        ax.text(
                            b.get_x() + b.get_width() / 2,
                            b.get_height() + 0.008,
                            f"{b.get_height():.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                if "cross_fold_stacking" in method_sel:
                    vals_c = [
                        float(
                            sub[(sub["embedder"] == e) & (sub["method"] == "cross_fold_stacking")][metric_sel].iloc[0]
                        )
                        if not sub[(sub["embedder"] == e) & (sub["method"] == "cross_fold_stacking")].empty
                        else 0.0
                        for e in embedders
                    ]
                    bars_c = ax.bar(x + width / 2, vals_c, width, label="Cross-Fold Stacking", color="#dd6b20")
                    for b in bars_c:
                        ax.text(
                            b.get_x() + b.get_width() / 2,
                            b.get_height() + 0.008,
                            f"{b.get_height():.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

                ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Chance (0.50)")
                ax.set_xticks(x)
                ax.set_xticklabels([e.upper() for e in embedders])
                ax.set_ylim(0.45, 0.78)
                ax.set_ylabel(metric_sel.upper())
                ax.legend(loc="lower right", fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        st.divider()
        st.markdown("#### Full Best-Config Table (All Embedders × Normal & Cross-Fold × 4k & 67k)")
        show_cols = [
            "size",
            "embedder",
            "method",
            "meta_model",
            "experiment",
            "n",
            "accuracy",
            "f1",
            "roc_auc",
            "wilson_lo",
            "wilson_hi",
            "z_vs_chance",
            "mcnemar_p",
        ]
        st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)

        if not ztest_df.empty:
            st.divider()
            st.markdown("#### Normal vs. Cross-Fold Stacking — Two-Proportion Z-Tests (Holm-Corrected)")
            z_view = ztest_df[ztest_df["size"].isin(size_sel)][
                [
                    "size",
                    "embedder",
                    "normal_acc",
                    "crossfold_acc",
                    "delta_acc",
                    "normal_f1",
                    "crossfold_f1",
                    "delta_f1",
                    "z",
                    "p_value",
                    "p_holm",
                    "significant_holm_0_05",
                ]
            ]
            st.dataframe(z_view, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: STATISTICAL VALIDATION (4k & 67k)
# ==============================================================================
with tab_stats:
    st.subheader("Statistical Validation — Cross-Fold Sentence-T5 Holdout")
    stats_size = st.radio(
        "Select Dataset to Inspect",
        ["67k", "4k"],
        horizontal=True,
        format_func=lambda s: "67k Holdout (n = 13,427)" if s == "67k" else "4k Holdout (n = 800)",
    )
    stats_data = load_stats_json(stats_size)
    fig_dir = STATS_67K_FIG_DIR if stats_size == "67k" else STATS_4K_FIG_DIR

    if stats_data:
        tests = stats_data["tests"]
        ci = tests["wilson_ci_95_accuracy"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"{stats_size.upper()} Holdout Acc",
            f"{stats_data['accuracy']:.2%}",
            f"95% CI: [{ci['low']:.2%}, {ci['high']:.2%}]",
        )
        m2.metric(
            f"{stats_size.upper()} ROC-AUC",
            f"{stats_data['roc_auc']:.4f}",
            f"Macro-F1: {stats_data['macro_f1']:.4f}",
        )
        m3.metric(
            "Z-test vs Chance (0.5)",
            f"z = {tests['z_accuracy_vs_chance_0_5']['z']:.2f}",
            f"p = {tests['z_accuracy_vs_chance_0_5']['p_value']:.2e}",
        )
        m4.metric(
            "Welch t (Score Sep.)",
            f"t = {tests['welch_t_scores_factual_vs_nonfactual']['statistic']:.2f}",
            f"Cohen's d = {tests['welch_t_scores_factual_vs_nonfactual']['cohens_d']:.3f}",
        )

    st.divider()
    v1, v2 = st.columns(2)
    with v1:
        show_image_if_exists(
            fig_dir / f"confusion_matrix_{stats_size}.png",
            f"{stats_size.upper()} Holdout Confusion Matrix",
        )
    with v2:
        show_image_if_exists(
            fig_dir / f"score_hist_by_true_class_{stats_size}.png",
            f"{stats_size.upper()} Predicted Score Distribution by True Class",
        )

    v3, v4 = st.columns(2)
    with v3:
        show_image_if_exists(
            fig_dir / f"wordcloud_correct_{stats_size}.png",
            f"{stats_size.upper()} Correctly Classified Claims — Word Cloud",
        )
    with v4:
        show_image_if_exists(
            fig_dir / f"wordcloud_misclassified_{stats_size}.png",
            f"{stats_size.upper()} Misclassified Claims — Word Cloud",
        )

# ==============================================================================
# TAB 4: EDA & CLASS SEPARABILITY
# ==============================================================================
with tab_eda:
    st.subheader("Exploratory Data Analysis & Dimensionality Reduction")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        show_image_if_exists(COURSE_FIG_DIR / "eda_class_balance.png", "Class Balance (4k Balanced Subset)")
    with r1c2:
        show_image_if_exists(COURSE_FIG_DIR / "eda_length_by_class.png", "Claim Length Distribution by Class")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        show_image_if_exists(COURSE_FIG_DIR / "dim_svd_explained_variance.png", "TruncatedSVD Explained Variance")
    with r2c2:
        show_image_if_exists(COURSE_FIG_DIR / "dim_svd_correlation_heatmap.png", "SVD Component Correlation Heatmap")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        show_image_if_exists(COURSE_FIG_DIR / "separability_pca2d.png", "PCA 2D Class Separability")
    with r3c2:
        show_image_if_exists(COURSE_FIG_DIR / "separability_lda1d.png", "LDA 1D Class Separability")

# ==============================================================================
# TAB 5: EXPLAINABILITY (SHAP) — LIVE FOR ANY WORDS (4k & 67k)
# ==============================================================================
with tab_shap:
    st.subheader("🧠 Interactive Live SHAP Explainability — Any Claim / Words (4k vs 67k)")
    st.caption(
        "Type any claim or words below to see exact LinearSHAP values "
        "(φᵢ = wᵢ(xᵢ − E[xᵢ])) for BOTH the 4k and 67k models side-by-side. "
        "Green = pushes toward FACTUAL, Red = pushes toward NON-FACTUAL."
    )

    pipe_4k, bg_4k, bundle_67k = load_shap_models()
    sample_df_shap = load_sample_data()

    sc1, sc2 = st.columns([3, 1])
    with sc2:
        if st.button("🎲 Random FEVER Claim", key="shap_rand_btn", use_container_width=True):
            if not sample_df_shap.empty:
                row = sample_df_shap.sample(1).iloc[0]
                st.session_state["shap_claim_input"] = row["claim"]
        if st.button("📋 Use Claim from Classifier Tab", key="shap_sync_btn", use_container_width=True):
            st.session_state["shap_claim_input"] = st.session_state.get(
                "claim_input", "Kurupt is a priest."
            )

    with sc1:
        shap_text = st.text_area(
            "Enter any claim or words to explain with SHAP",
            value=st.session_state.get(
                "shap_claim_input",
                "Jeff Goldblum has received nominations for anything except an Emmy.",
            ),
            height=90,
        )

    if shap_text.strip() and bg_4k is not None and bundle_67k is not None:
        res_4k = compute_linear_shap(pipe_4k, bg_4k["mean_x"], bg_4k["base_value"], shap_text)
        res_67k = compute_linear_shap(
            bundle_67k["pipe"], bundle_67k["mean_x"], bundle_67k["base_value"], shap_text
        )
        m67 = bundle_67k.get("metrics", {})

        col_4k, col_67k = st.columns(2)

        for col, title, res, subtitle in [
            (
                col_4k,
                "4k Model — Live SHAP (n_train=2,560 | 4,656 vocab)",
                res_4k,
                "4k Test Acc: 55.75% | ROC-AUC: 0.6007",
            ),
            (
                col_67k,
                "67k Model — Live SHAP (n_train=53,707 | 20,000 vocab)",
                res_67k,
                f"67k Test Acc: {m67.get('test_accuracy', 0):.2%} | ROC-AUC: {m67.get('test_roc_auc', 0):.4f}",
            ),
        ]:
            with col:
                st.markdown(f"### {title}")
                st.caption(subtitle)
                if res["pred"] == 0:
                    st.success(
                        f"**FACTUAL** — P(factual) = {res['p_factual']:.1%}  |  "
                        f"Base E[f(x)] = {res['base_value']:+.3f} → f(x) = {res['log_odds']:+.3f}"
                    )
                else:
                    st.error(
                        f"**NON-FACTUAL** — P(non-factual) = {res['p_nonfactual']:.1%}  |  "
                        f"Base E[f(x)] = {res['base_value']:+.3f} → f(x) = {res['log_odds']:+.3f}"
                    )

                st.markdown("**Word-by-Word SHAP Highlight** *(Green = Factual, Red = Non-Factual)*:")
                st.markdown(render_highlighted_claim(shap_text, res["shap_df"]), unsafe_allow_html=True)

                sdf = res["shap_df"]
                if sdf.empty:
                    st.warning("No tokens from this input matched the model vocabulary.")
                else:
                    top_k = sdf.head(12).iloc[::-1]
                    fig, ax = plt.subplots(figsize=(6.5, max(2.8, 0.36 * len(top_k))))
                    colors = ["#d9534f" if v > 0 else "#2e8b57" for v in top_k["shap_value"]]
                    ax.barh(top_k["word / n-gram"], top_k["shap_value"], color=colors)
                    ax.axvline(0, color="black", linewidth=0.9)
                    ax.set_xlabel("SHAP value  (← Pushes FACTUAL  |  Pushes NON-FACTUAL →)")
                    ax.set_title("Top Word / Bigram SHAP Contributions")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    with st.expander("View exact SHAP values table"):
                        st.dataframe(sdf, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔎 Single Word / Bigram Global Lookup (4k vs 67k)")
        lookup_word = st.text_input(
            "Type any word or 2-word phrase to check its learned direction in 4k & 67k",
            placeholder="e.g. born, only, not, film, american, died, was",
        ).strip().lower()
        if lookup_word:
            rows_lookup = []
            for label_name, pipe_obj in [("4k Model", pipe_4k), ("67k Model", bundle_67k["pipe"])]:
                vocab = pipe_obj.named_steps["tfidf"].vocabulary_
                w_vec = pipe_obj.named_steps["clf"].coef_[0]
                if lookup_word in vocab:
                    wt = float(w_vec[vocab[lookup_word]])
                    rows_lookup.append(
                        {
                            "Model": label_name,
                            "Token": lookup_word,
                            "In Vocabulary": "Yes",
                            "Learned Weight": round(wt, 4),
                            "Effect": "Pushes NON-FACTUAL (+)" if wt > 0 else "Pushes FACTUAL (-)",
                        }
                    )
                else:
                    rows_lookup.append(
                        {
                            "Model": label_name,
                            "Token": lookup_word,
                            "In Vocabulary": "No (OOV)",
                            "Learned Weight": None,
                            "Effect": "Not in vocabulary",
                        }
                    )
            st.dataframe(pd.DataFrame(rows_lookup), use_container_width=True, hide_index=True)

    with st.expander("📄 Reference Static SHAP Figures from Course Report"):
        s1, s2 = st.columns(2)
        with s1:
            show_image_if_exists(COURSE_FIG_DIR / "shap_top_features.png", "Top Features by Mean |SHAP|")
        with s2:
            show_image_if_exists(COURSE_FIG_DIR / "shap_summary.png", "SHAP Summary Beeswarm Plot")
        show_image_if_exists(COURSE_FIG_DIR / "shap_local_example.png", "Local SHAP Waterfall / Force Example")
