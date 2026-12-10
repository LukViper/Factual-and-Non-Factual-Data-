"""
Statistical validation + class word clouds for factual vs non-factual claims.

All numbers are computed from existing project artifacts only:
  - results_stacking_17/MASTER_stacking_17.xlsx
  - results_stacking_17/misclassified_cross_fold/{4k,67k}/all_holdout_*.csv
  - results_stacking_17/misclassified_cross_fold/summary_token_influence.csv

Outputs under:
  results_stacking_17/statistical_validation/
  docs/figures/stats/
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parent.parent
MASTER = ROOT / "results_stacking_17" / "MASTER_stacking_17.xlsx"
MIS_ROOT = ROOT / "results_stacking_17" / "misclassified_cross_fold"
OUT = ROOT / "results_stacking_17" / "statistical_validation"
FIG = ROOT / "docs" / "figures" / "stats"

STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "been", "being", "by", "with", "as", "at", "from", "that", "this",
    "it", "its", "his", "her", "their", "who", "which", "has", "have", "had", "not",
    "but", "into", "over", "after", "before", "about", "than", "then", "also", "such",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOP and len(t) > 1]


def z_two_proportions(x1: int, n1: int, x2: int, n2: int) -> dict:
    """Two-proportion Z-test (pooled). Returns z, p, p1, p2, diff."""
    p1 = x1 / n1
    p2 = x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"z": 0.0, "p_value": 1.0, "p1": p1, "p2": p2, "diff": p1 - p2}
    z = (p1 - p2) / se
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"z": float(z), "p_value": float(pval), "p1": float(p1), "p2": float(p2), "diff": float(p1 - p2)}


def z_one_proportion(x: int, n: int, p0: float = 0.5) -> dict:
    """One-sample proportion Z-test vs p0."""
    phat = x / n
    se = math.sqrt(p0 * (1 - p0) / n)
    z = (phat - p0) / se
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"z": float(z), "p_value": float(pval), "phat": float(phat), "p0": p0, "n": n, "x": x}


def wilson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    z = stats.norm.ppf(1 - alpha / 2)
    phat = x / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    return float(centre - half), float(centre + half)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def mcnemar_from_discordant(b: int, c: int) -> dict:
    """McNemar exact/chi2 on discordant pairs (b, c). Continuity-corrected chi2 when b+c>=25."""
    n = b + c
    if n == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b": b, "c": c, "method": "none"}
    if n < 25:
        # exact binomial two-sided
        p = stats.binomtest(b, n, 0.5).pvalue
        return {"statistic": float(b), "p_value": float(p), "b": b, "c": c, "method": "exact_binomial"}
    stat = (abs(b - c) - 1) ** 2 / n
    p = 1 - stats.chi2.cdf(stat, 1)
    return {"statistic": float(stat), "p_value": float(p), "b": b, "c": c, "method": "chi2_continuity"}


def bootstrap_ci(values: np.ndarray, stat_fn, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    stats_ = []
    n = len(values)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats_.append(stat_fn(values[idx]))
    lo, hi = np.percentile(stats_, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(stat_fn(values))


def make_wordcloud(freqs: dict[str, float], path: Path, title: str) -> None:
    if not freqs:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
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


def analyze_holdout(size: str) -> dict:
    path = MIS_ROOT / size / f"all_holdout_cross_fold_{size}_t5.csv"
    df = pd.read_csv(path)
    # label: 0=factual, 1=non-factual
    y_true = df["label"].to_numpy()
    y_pred = df["pred_label"].to_numpy()
    scores = df["score"].to_numpy()
    correct = df["correct"].astype(bool).to_numpy()
    n = len(df)
    n_correct = int(correct.sum())

    # class slices
    factual = df[df["true_name"] == "factual"]
    nonfact = df[df["true_name"] == "non-factual"]
    pred_f = df[df["pred_name"] == "factual"]
    pred_nf = df[df["pred_name"] == "non-factual"]
    mis = df[~df["correct"]]
    ok = df[df["correct"]]

    # confusion
    # rows true, cols pred; order factual, non-factual
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    # tn = true factual predicted factual; fp = true factual -> non-factual
    # fn = true non-factual -> factual; tp = true non-factual predicted non-factual

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=["factual", "non-factual"], digits=4, output_dict=True
    )
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")

    # Z-tests
    z_acc_chance = z_one_proportion(n_correct, n, 0.5)
    # class-wise accuracy (recall)
    z_recall_classes = z_two_proportions(tn, tn + fp, tp, tp + fn)  # factual recall vs non-factual recall
    # error rates by true class
    err_f = fp  # factual errors
    err_nf = fn
    z_err_classes = z_two_proportions(err_f, tn + fp, err_nf, tp + fn)
    # short vs long claims (error)
    short = df[df["n_tokens"] <= 10]
    long = df[df["n_tokens"] > 10]
    z_len_err = z_two_proportions(
        int((~short["correct"]).sum()),
        len(short),
        int((~long["correct"]).sum()),
        len(long),
    )

    # McNemar bias: FP vs FN (symmetric errors?)
    mcn = mcnemar_from_discordant(fp, fn)

    # Chi-square independence (true vs pred)
    chi2 = stats.chi2_contingency(cm)

    # t-tests on scores: true factual vs true non-factual
    t_scores = stats.ttest_ind(factual["score"], nonfact["score"], equal_var=False)
    # t-tests on tokens: mis vs ok
    t_tokens = stats.ttest_ind(mis["n_tokens"], ok["n_tokens"], equal_var=False)
    mw_tokens = stats.mannwhitneyu(mis["n_tokens"], ok["n_tokens"], alternative="two-sided")
    # KS on score distributions
    ks_scores = stats.ks_2samp(factual["score"], nonfact["score"])

    # binomial test accuracy vs 0.5
    binom = stats.binomtest(n_correct, n, 0.5)

    # Wilson CI for accuracy
    wlo, whi = wilson_ci(n_correct, n)

    # bootstrap CI accuracy (resampling rows)
    correct_arr = correct.astype(float)
    blo, bhi, bpoint = bootstrap_ci(correct_arr, np.mean, n_boot=2000, seed=42)

    # effect sizes
    d_scores = cohens_d(factual["score"].to_numpy(), nonfact["score"].to_numpy())
    d_tokens = cohens_d(mis["n_tokens"].to_numpy(), ok["n_tokens"].to_numpy())

    # predicted-class composition vs actual (balance)
    pred_counts = df["pred_name"].value_counts().to_dict()
    true_counts = df["true_name"].value_counts().to_dict()

    out = {
        "size": size,
        "source_csv": str(path),
        "n_holdout": n,
        "n_correct": n_correct,
        "n_misclassified": int((~correct).sum()),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "roc_auc": auc,
        "confusion": {"tn_factual": tn, "fp_fact_as_nonfact": fp, "fn_nonfact_as_fact": fn, "tp_nonfactual": tp},
        "per_class": {
            "factual": {
                "precision": float(prec[0]),
                "recall": float(rec[0]),
                "f1": float(f1[0]),
                "support": int(support[0]),
            },
            "non-factual": {
                "precision": float(prec[1]),
                "recall": float(rec[1]),
                "f1": float(f1[1]),
                "support": int(support[1]),
            },
        },
        "sklearn_report": report,
        "true_counts": true_counts,
        "pred_counts": pred_counts,
        "score_means": {
            "factual_true": float(factual["score"].mean()),
            "nonfactual_true": float(nonfact["score"].mean()),
            "factual_true_std": float(factual["score"].std(ddof=1)),
            "nonfactual_true_std": float(nonfact["score"].std(ddof=1)),
        },
        "token_means": {
            "mis": float(mis["n_tokens"].mean()),
            "ok": float(ok["n_tokens"].mean()),
            "mis_std": float(mis["n_tokens"].std(ddof=1)),
            "ok_std": float(ok["n_tokens"].std(ddof=1)),
        },
        "tests": {
            "z_accuracy_vs_chance_0_5": z_acc_chance,
            "z_recall_factual_vs_nonfactual": z_recall_classes,
            "z_error_rate_factual_vs_nonfactual": z_err_classes,
            "z_error_rate_short_le10_vs_long": z_len_err,
            "mcnemar_fp_vs_fn_class_bias": mcn,
            "chi2_true_vs_pred": {
                "statistic": float(chi2[0]),
                "p_value": float(chi2[1]),
                "dof": int(chi2[2]),
            },
            "welch_t_scores_factual_vs_nonfactual": {
                "statistic": float(t_scores.statistic),
                "p_value": float(t_scores.pvalue),
                "cohens_d": d_scores,
            },
            "welch_t_tokens_mis_vs_ok": {
                "statistic": float(t_tokens.statistic),
                "p_value": float(t_tokens.pvalue),
                "cohens_d": d_tokens,
            },
            "mannwhitney_tokens_mis_vs_ok": {
                "statistic": float(mw_tokens.statistic),
                "p_value": float(mw_tokens.pvalue),
            },
            "ks_scores_factual_vs_nonfactual": {
                "statistic": float(ks_scores.statistic),
                "p_value": float(ks_scores.pvalue),
            },
            "binomial_accuracy_vs_0_5": {
                "statistic": int(n_correct),
                "p_value": float(binom.pvalue),
            },
            "wilson_ci_95_accuracy": {"low": wlo, "high": whi},
            "bootstrap_ci_95_accuracy": {"low": blo, "high": bhi, "point": bpoint},
        },
        "length_bins": (
            df.assign(
                len_bin=pd.cut(
                    df["n_tokens"],
                    bins=[0, 5, 10, 15, 20, 10_000],
                    labels=["1-5", "6-10", "11-15", "16-20", "21+"],
                    right=True,
                )
            )
            .groupby("len_bin", observed=False)
            .agg(n=("correct", "size"), error_rate=("correct", lambda s: float(1.0 - s.mean())))
            .reset_index()
            .to_dict(orient="records")
        ),
    }

    # Word clouds
    fig_dir = FIG / size
    fig_dir.mkdir(parents=True, exist_ok=True)
    clouds = {
        "actual_factual": (factual["claim"], f"{size}: Actual factual claims"),
        "actual_nonfactual": (nonfact["claim"], f"{size}: Actual non-factual claims"),
        "predicted_factual": (pred_f["claim"], f"{size}: Predicted factual claims"),
        "predicted_nonfactual": (pred_nf["claim"], f"{size}: Predicted non-factual claims"),
        "misclassified": (mis["claim"], f"{size}: Misclassified claims"),
        "mis_factual_as_nonfactual": (
            df[(df["true_name"] == "factual") & (df["pred_name"] == "non-factual")]["claim"],
            f"{size}: Misclassified factual→non-factual",
        ),
        "mis_nonfactual_as_factual": (
            df[(df["true_name"] == "non-factual") & (df["pred_name"] == "factual")]["claim"],
            f"{size}: Misclassified non-factual→factual",
        ),
        "correct": (ok["claim"], f"{size}: Correctly classified claims"),
    }
    cloud_paths = {}
    for key, (claims, title) in clouds.items():
        freq = Counter(t for c in claims for t in tokenize(c))
        p = fig_dir / f"wordcloud_{key}_{size}.png"
        make_wordcloud(dict(freq.most_common(150)), p, title)
        cloud_paths[key] = str(p)
        # also save token freqs
        pd.DataFrame(freq.most_common(100), columns=["token", "count"]).to_csv(
            OUT / size / f"tokens_{key}_{size}.csv", index=False
        )

    # lift mis vs ok
    mis_freq = Counter(t for c in mis["claim"] for t in tokenize(c))
    ok_freq = Counter(t for c in ok["claim"] for t in tokenize(c))
    mis_n = sum(mis_freq.values()) or 1
    ok_n = sum(ok_freq.values()) or 1
    rel = {
        t: (mis_freq[t] / mis_n) / max(ok_freq.get(t, 0) / ok_n, 1e-6)
        for t in mis_freq
        if mis_freq[t] >= 3
    }
    lift_path = fig_dir / f"wordcloud_lift_mis_over_ok_{size}.png"
    make_wordcloud(rel, lift_path, f"{size}: Tokens enriched in misclassified (lift)")
    cloud_paths["lift_mis_over_ok"] = str(lift_path)

    # confusion heatmap
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred factual", "pred non-factual"])
    ax.set_yticklabels(["true factual", "true non-factual"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=14)
    ax.set_title(f"{size} holdout confusion (cross-fold T5)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    cm_path = fig_dir / f"confusion_matrix_{size}.png"
    fig.savefig(cm_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    cloud_paths["confusion_matrix"] = str(cm_path)

    # score distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(factual["score"], bins=30, alpha=0.55, label="true factual", color="#2c7fb8")
    ax.hist(nonfact["score"], bins=30, alpha=0.55, label="true non-factual", color="#f03b20")
    ax.set_xlabel("Meta positive-class score")
    ax.set_ylabel("Count")
    ax.set_title(f"{size}: Score distributions by true class")
    ax.legend()
    fig.tight_layout()
    score_path = fig_dir / f"score_hist_by_true_class_{size}.png"
    fig.savefig(score_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    cloud_paths["score_hist"] = str(score_path)

    out["figure_paths"] = cloud_paths
    return out


def analyze_master_comparisons() -> dict:
    """Z-tests on holdout accuracies from MASTER workbook (authentic tn/fp/fn/tp)."""
    hold_n = pd.read_excel(MASTER, sheet_name="Normal_Holdout_All")
    hold_cf = pd.read_excel(MASTER, sheet_name="CrossFold_Holdout_All")
    best = pd.read_excel(MASTER, sheet_name="Best_Compare_All")

    # best per size×embedder×method
    rows = []
    for _, r in best.iterrows():
        size, emb, method = r["size"], r["embedder"], r["method"]
        if method == "normal_stacking":
            sub = hold_n[(hold_n["size"] == size) & (hold_n["embedder"] == emb) & (hold_n["meta_model"] == r["meta_model"])]
        else:
            sub = hold_cf[
                (hold_cf["size"] == size)
                & (hold_cf["embedder"] == emb)
                & (hold_cf["meta_model"] == r["meta_model"])
                & (hold_cf["experiment"] == r["experiment"])
            ]
        if sub.empty:
            continue
        s = sub.iloc[0]
        n = int(s["n"])
        correct = int(round(float(s["accuracy"]) * n))
        # prefer exact from confusion if present
        if not pd.isna(s.get("tn")):
            correct = int(s["tn"] + s["tp"])
            n = int(s["tn"] + s["fp"] + s["fn"] + s["tp"])
        wlo, whi = wilson_ci(correct, n)
        zc = z_one_proportion(correct, n, 0.5)
        # class recalls from confusion
        tn, fp, fn, tp = int(s["tn"]), int(s["fp"]), int(s["fn"]), int(s["tp"])
        z_rec = z_two_proportions(tn, tn + fp, tp, tp + fn)
        mcn = mcnemar_from_discordant(fp, fn)
        rows.append(
            {
                "size": size,
                "embedder": emb,
                "method": method,
                "meta_model": r["meta_model"],
                "experiment": r.get("experiment", "—"),
                "n": n,
                "accuracy": float(s["accuracy"]),
                "f1": float(s["f1"]),
                "roc_auc": float(s["roc_auc"]),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "factual_recall": tn / (tn + fp) if (tn + fp) else float("nan"),
                "nonfactual_recall": tp / (tp + fn) if (tp + fn) else float("nan"),
                "wilson_lo": wlo,
                "wilson_hi": whi,
                "z_vs_chance": zc["z"],
                "p_vs_chance": zc["p_value"],
                "z_recall_diff": z_rec["z"],
                "p_recall_diff": z_rec["p_value"],
                "mcnemar_stat": mcn["statistic"],
                "mcnemar_p": mcn["p_value"],
                "mcnemar_method": mcn["method"],
            }
        )
    best_df = pd.DataFrame(rows)

    # paired-ish two-proportion Z between normal vs CF best accuracies (same n, different preds —
    # approximate marginal comparison; note not McNemar without paired IDs)
    pairwise = []
    for (size, emb), g in best.groupby(["size", "embedder"]):
        nrm = g[g["method"] == "normal_stacking"].iloc[0]
        cf = g[g["method"] == "cross_fold_stacking"].iloc[0]
        n = 800 if size == "4k" else 13427
        x1 = int(round(float(nrm["accuracy"]) * n))
        x2 = int(round(float(cf["accuracy"]) * n))
        # refine from best_df confusion if available
        r1 = best_df[(best_df["size"] == size) & (best_df["embedder"] == emb) & (best_df["method"] == "normal_stacking")]
        r2 = best_df[(best_df["size"] == size) & (best_df["embedder"] == emb) & (best_df["method"] == "cross_fold_stacking")]
        if not r1.empty and not r2.empty:
            n = int(r1.iloc[0]["n"])
            x1 = int(r1.iloc[0]["tn"] + r1.iloc[0]["tp"])
            x2 = int(r2.iloc[0]["tn"] + r2.iloc[0]["tp"])
        zt = z_two_proportions(x1, n, x2, n)
        pairwise.append(
            {
                "size": size,
                "embedder": emb,
                "normal_acc": float(nrm["accuracy"]),
                "crossfold_acc": float(cf["accuracy"]),
                "delta_acc": float(cf["accuracy"] - nrm["accuracy"]),
                "normal_f1": float(nrm["f1"]),
                "crossfold_f1": float(cf["f1"]),
                "delta_f1": float(cf["f1"] - nrm["f1"]),
                "n": n,
                "z": zt["z"],
                "p_value": zt["p_value"],
                "note": "Two-proportion Z on holdout accuracies (marginal; not McNemar).",
            }
        )
    pair_df = pd.DataFrame(pairwise)

    # Holm–Bonferroni on pairwise p-values
    pvals = pair_df["p_value"].to_numpy()
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * pvals[idx]
        adj = min(max(adj, prev), 1.0)
        adjusted[idx] = adj
        prev = adj
    pair_df["p_holm"] = adjusted
    pair_df["significant_holm_0_05"] = pair_df["p_holm"] < 0.05

    return {"best_with_tests": best_df, "normal_vs_cf_ztests": pair_df}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for size in ["4k", "67k"]:
        (OUT / size).mkdir(parents=True, exist_ok=True)
        print(f"Analyzing holdout {size}...", flush=True)
        res = analyze_holdout(size)
        all_results[size] = res
        # JSON (drop huge sklearn nested floats ok)
        with open(OUT / size / f"stats_{size}.json", "w") as f:
            json.dump(res, f, indent=2, default=str)
        # flat tests table
        tests = res["tests"]
        flat = []
        for name, d in tests.items():
            row = {"test": name}
            if isinstance(d, dict):
                row.update({k: v for k, v in d.items()})
            flat.append(row)
        pd.DataFrame(flat).to_csv(OUT / size / f"tests_{size}.csv", index=False)
        pd.DataFrame(res["length_bins"]).to_csv(OUT / size / f"error_by_length_{size}.csv", index=False)

    print("Analyzing MASTER comparisons...", flush=True)
    master = analyze_master_comparisons()
    master["best_with_tests"].to_csv(OUT / "best_configs_with_tests.csv", index=False)
    master["normal_vs_cf_ztests"].to_csv(OUT / "normal_vs_crossfold_ztests.csv", index=False)

    # summary markdown for humans
    lines = [
        "# Statistical Validation — Factual vs Non-Factual",
        "",
        "Source artifacts only: `MASTER_stacking_17.xlsx`, `all_holdout_cross_fold_*_t5.csv`.",
        "",
    ]
    for size in ["4k", "67k"]:
        r = all_results[size]
        t = r["tests"]
        lines += [
            f"## {size} (cross-fold Sentence-T5 holdout)",
            f"- n={r['n_holdout']}, accuracy={r['accuracy']:.4f}, macro-F1={r['macro_f1']:.4f}, ROC-AUC={r['roc_auc']:.4f}",
            f"- Confusion: TN={r['confusion']['tn_factual']}, FP={r['confusion']['fp_fact_as_nonfact']}, FN={r['confusion']['fn_nonfact_as_fact']}, TP={r['confusion']['tp_nonfactual']}",
            f"- Z accuracy vs 0.5: z={t['z_accuracy_vs_chance_0_5']['z']:.3f}, p={t['z_accuracy_vs_chance_0_5']['p_value']:.3e}",
            f"- Wilson 95% CI accuracy: [{t['wilson_ci_95_accuracy']['low']:.4f}, {t['wilson_ci_95_accuracy']['high']:.4f}]",
            f"- Welch t (scores factual vs non-factual): t={t['welch_t_scores_factual_vs_nonfactual']['statistic']:.3f}, p={t['welch_t_scores_factual_vs_nonfactual']['p_value']:.3e}, d={t['welch_t_scores_factual_vs_nonfactual']['cohens_d']:.3f}",
            f"- Welch t (tokens mis vs ok): t={t['welch_t_tokens_mis_vs_ok']['statistic']:.3f}, p={t['welch_t_tokens_mis_vs_ok']['p_value']:.3e}",
            f"- Mann–Whitney tokens: U={t['mannwhitney_tokens_mis_vs_ok']['statistic']:.1f}, p={t['mannwhitney_tokens_mis_vs_ok']['p_value']:.3e}",
            f"- McNemar FP vs FN: stat={t['mcnemar_fp_vs_fn_class_bias']['statistic']:.3f}, p={t['mcnemar_fp_vs_fn_class_bias']['p_value']:.3e}",
            f"- Chi² true×pred: χ²={t['chi2_true_vs_pred']['statistic']:.3f}, p={t['chi2_true_vs_pred']['p_value']:.3e}",
            "",
        ]
    lines += ["## Normal vs Cross-fold (two-proportion Z on holdout accuracies)", ""]
    for _, row in master["normal_vs_cf_ztests"].iterrows():
        lines.append(
            f"- {row['size']}/{row['embedder']}: Δacc={row['delta_acc']:+.4f}, z={row['z']:.3f}, p={row['p_value']:.4f}, p_Holm={row['p_holm']:.4f}, sig={bool(row['significant_holm_0_05'])}"
        )
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    with open(OUT / "all_holdout_stats.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print("Wrote", OUT, flush=True)
    print("Figures", FIG, flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
