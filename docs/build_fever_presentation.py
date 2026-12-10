"""
Build the 23CSE301 FEVER project presentation from
docs/presentatiom/Template Presentation.pptx (official course template).
"""
from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "presentatiom" / "Template Presentation.pptx"
OUT = ROOT / "FEVER_Project_Presentation.pptx"
OUT_PKG = ROOT / "submission_package" / "presentation" / "FEVER_Project_Presentation.pptx"
FIG_COURSE = ROOT / "figures" / "course"
FIG_STATS = ROOT / "figures" / "stats"

TITLE = (
    "Statistical Evaluation of Claim-Only Factual vs Non-Factual\n"
    "Classification on FEVER with Cross-Fold Stacking"
)
TEAM = [
    ("1", "BL.SC.U4CSE24257", "Shasank Dahal", "CSE"),
    ("2", "BL.SC.U4CSE24206", "B Sai Harshavardhan", "CSE"),
    ("3", "BL.SC.U4CSE24255", "Velagapudi Ruthvika", "CSE"),
]


def set_runs_text(shape, lines: list[tuple[str, int | None]]):
    """Replace placeholder text with multi-line runs. lines: (text, size_pt|None)."""
    tf = shape.text_frame
    # Keep first paragraph structure; clear extras
    p0 = tf.paragraphs[0]
    # Clear all paragraphs content
    for p in list(tf.paragraphs):
        for r in list(p.runs):
            r.text = ""
    # Use vertical tab style like template for title slide if multiple lines
    # Simpler: set paragraph texts
    # Wipe XML paragraphs beyond first then rebuild
    text_frame_xml = tf._txBody
    # remove all but first <a:p>
    ps = text_frame_xml.findall(qn("a:p"))
    for p in ps[1:]:
        text_frame_xml.remove(p)
    # clear first paragraph runs
    p0 = tf.paragraphs[0]
    for r in list(p0.runs):
        r._r.getparent().remove(r._r)
    # add first line
    if not lines:
        return
    r = p0.add_run()
    r.text = lines[0][0]
    if lines[0][1]:
        r.font.size = Pt(lines[0][1])
    for text, size in lines[1:]:
        p = tf.add_paragraph()
        rr = p.add_run()
        rr.text = text
        if size:
            rr.font.size = Pt(size)


def clear_and_bullets(shape_or_tf, bullets: list[str], size_pt: int = 16, bold_first: bool = False):
    """Write bullet paragraphs into a text frame / shape."""
    tf = shape_or_tf if hasattr(shape_or_tf, "paragraphs") else shape_or_tf.text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.level = 0
        p.font.size = Pt(size_pt)
        p.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
        if i == 0 and bold_first:
            p.font.bold = True
        p.space_after = Pt(6)


def add_textbox(slide, left, top, width, height, bullets: list[str], size_pt: int = 15):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    clear_and_bullets(tf, bullets, size_pt=size_pt)
    return box


def add_picture_fit(slide, path: Path, left, top, width, height):
    if not path.exists():
        return None
    return slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def set_table_cell(cell, text: str, size_pt: int = 10, bold: bool = False):
    cell.text = text
    for p in cell.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)


def expand_table_rows(table, target_rows: int):
    """Duplicate the last row XML until table has target_rows."""
    tbl = table._tbl
    while len(table.rows) < target_rows:
        last = tbl.tr_lst[-1]
        new = copy.deepcopy(last)
        # clear text in new row
        for tc in new.findall(qn("a:tc")):
            for t in tc.iter(qn("a:t")):
                t.text = ""
        tbl.append(new)


def _replace_textframe_paragraphs(tf, lines: list[tuple[str, int, bool]]):
    """Fully replace a text frame's paragraphs (removes leftover \\x0b placeholder text)."""
    txBody = tf._txBody
    for p_xml in list(txBody.findall(qn("a:p"))):
        txBody.remove(p_xml)
    # Minimal empty paragraph required by OOXML, then fill via python-pptx API
    empty = etree.SubElement(txBody, qn("a:p"))
    # Now paragraphs[0] exists
    for i, (text, size, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        # clear any auto runs
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
    # remove the extra empty paragraph if we added one before fill and first line used it
    # (paragraphs[0] was the empty one we created — already overwritten)


def fill_title_slide(prs: Presentation):
    slide = prs.slides[0]
    for shape in slide.shapes:
        if shape.has_text_frame and (
            "Title of the Project" in shape.text_frame.text
            or "23CSE301" in shape.text_frame.text
        ):
            _replace_textframe_paragraphs(
                shape.text_frame,
                [
                    ("Statistical Evaluation of Claim-Only Factual vs Non-Factual", 22, True),
                    ("Classification on FEVER with Cross-Fold Stacking", 20, True),
                    ("", 12, False),
                    ("23CSE301 – Machine Learning", 16, False),
                    ("Faculty Guide: Dr. Debanjali Bhattacharya", 14, False),
                    ("Amrita School of Computing, Bengaluru", 14, False),
                ],
            )

        if shape.has_table and len(shape.table.rows) == 4 and len(shape.table.columns) == 4:
            table = shape.table
            for i, (sno, regno, name, branch) in enumerate(TEAM):
                row = table.rows[i + 1]
                set_table_cell(row.cells[0], sno, 12)
                set_table_cell(row.cells[1], regno, 11)
                set_table_cell(row.cells[2], name, 12)
                set_table_cell(row.cells[3], branch, 12)


def fill_content_slides(prs: Presentation):
    # Slide 1 Background
    slide = prs.slides[1]
    add_textbox(
        slide,
        Inches(0.7),
        Inches(2.4),
        Inches(8.6),
        Inches(4.5),
        [
            "Misinformation detection needs fast claim verification when evidence retrieval is unavailable.",
            "FEVER (Thorne et al., NAACL 2018) provides Wikipedia-derived claims with Supported / Refuted / NEI labels.",
            "This project studies a claim-only binary setting: factual vs non-factual.",
            "We compare classical stacking vs cross-fold data-exchange stacking across 5 embedders and a 17-classifier suite.",
            "Evaluation includes EDA, dimensionality/separability, SHAP explainability, statistical tests, and word clouds.",
        ],
        size_pt=16,
    )

    # Slide 2 Problem
    slide = prs.slides[2]
    add_textbox(
        slide,
        Inches(0.7),
        Inches(2.4),
        Inches(8.6),
        Inches(4.5),
        [
            "Input: claim text only (evidence column unused at inference).",
            "Output: factual (Supported ∪ Refuted) vs non-factual (NotEnoughInfo).",
            "Data sizes: balanced 4,000 and 67,134 claims; stratified 80/20 holdout (seed 42).",
            "Challenge: classes overlap in low-dimensional projections; claim-only bias exists.",
            "Need: leakage-safe ensembles, train/val/test metrics, significance tests, and explainability.",
        ],
        size_pt=16,
    )

    # Slide 3 Objectives
    slide = prs.slides[3]
    add_textbox(
        slide,
        Inches(0.7),
        Inches(2.4),
        Inches(8.6),
        Inches(4.5),
        [
            "Build supervised + ensemble classifiers for claim-only factual vs non-factual labels (CO4/CO5).",
            "Perform EDA, preprocessing, TruncatedSVD dimensionality and class-separability analysis.",
            "Compare normal stacking vs cross-fold stacking (exchange ratios E0–E3).",
            "Implement SHAP explainability and save demo models (.joblib).",
            "Run Z-tests, t-tests, McNemar, χ², CIs; generate factual/non-factual/misclassified word clouds.",
            "Deliver 23CSE301 package: report, coversheet, presentation, code, data, models.",
        ],
        size_pt=15,
    )

    # Slide 4 Literature table
    slide = prs.slides[4]
    for shape in slide.shapes:
        if shape.has_table:
            table = shape.table
            expand_table_rows(table, 5)  # header + 4 papers
            rows = [
                (
                    "1",
                    "Thorne et al.",
                    "FEVER: Fact Extraction and VERification (NAACL 2018)",
                    "Large Wikipedia claim set with Supported/Refuted/NEI; evidence pipeline.",
                    "Claim-only binary setting still needed for fast filtering.",
                ),
                (
                    "2",
                    "Schuster et al.",
                    "Towards Debiasing Fact Verification Models (EMNLP 2019)",
                    "Claim-only BERT ≈61.7% (3-class); highlights claim-only bias.",
                    "Need binary claim-only baselines with statistical validation.",
                ),
                (
                    "3",
                    "Wolpert",
                    "Stacked Generalization (Neural Networks, 1992)",
                    "Meta-learner on base model outputs improves generalization.",
                    "Leakage-controlled Base/Meta fold roles for stacking.",
                ),
                (
                    "4",
                    "Wang / Aly et al.",
                    "LIAR (2017); FEVEROUS (2021)",
                    "Claim-only & structured/unstructured verification benchmarks.",
                    "Cross-dataset transfer left as future work.",
                ),
            ]
            for i, vals in enumerate(rows):
                for j, v in enumerate(vals):
                    set_table_cell(table.rows[i + 1].cells[j], v, size_pt=8)

    # Slide 5 Research gap
    slide = prs.slides[5]
    # title already "Research Gap"
    add_textbox(
        slide,
        Inches(0.85),
        Inches(2.6),
        Inches(8.3),
        Inches(4.0),
        [
            "Prior project tables reported Acc/F1/AUC without completed significance testing.",
            "Missing: class-separability plots, SVD correlation analysis, and SHAP interpretations.",
            "Missing: factual vs non-factual word clouds for actual, predicted, and misclassified claims.",
            "Cross-fold stacking needed explicit comparison against normal stacking under identical splits.",
            "This work fills those gaps using only authentic project artifacts (MASTER + holdout CSVs).",
        ],
        size_pt=15,
    )

    # Slide 6 Novelty
    slide = prs.slides[6]
    add_textbox(
        slide,
        Inches(0.6),
        Inches(2.0),
        Inches(8.8),
        Inches(4.8),
        [
            "Cross-fold data-exchange stacking with complementary Base/Meta fold roles and E0–E3 exchange.",
            "Large empirical matrix: 5 embedders × 17-classifier bases × 2 data sizes × 2 stacking methods.",
            "Full statistical validation: Z-tests, Welch t-tests, Mann–Whitney, McNemar, χ², Wilson/bootstrap CIs, Holm correction.",
            "SHAP explainability on TF–IDF Logistic Regression with saved demo pickles.",
            "Error analysis via length bins and word clouds (actual/predicted/misclassified).",
        ],
        size_pt=15,
    )

    # Slide 7 Dataset
    slide = prs.slides[7]
    for shape in slide.shapes:
        if shape.has_text_frame and "Source of data set" in shape.text_frame.text:
            clear_and_bullets(
                shape,
                [
                    "Source of data set:",
                    "https://fever.ai/  |  Paper: https://aclanthology.org/N18-1074/",
                    "Local CSV ≈22 MB (FEVER train): 145,449 rows; 135,545 unique claims after dedup.",
                    "Labels: factual = Supported∪Refuted (109,810); non-factual = NEI (35,639).",
                    "Balanced experiments: 4k (2k+2k) and 67k (33,567+33,567); seed 42; 80/20 holdout.",
                    "Evidence column is never used at inference (claim-only).",
                ],
                size_pt=14,
            )

    # Slide 8 EDA + figures
    slide = prs.slides[8]
    add_picture_fit(slide, FIG_COURSE / "eda_class_balance.png", Inches(0.4), Inches(1.85), Inches(4.6), Inches(2.5))
    add_picture_fit(slide, FIG_COURSE / "eda_length_by_class.png", Inches(5.1), Inches(1.85), Inches(4.5), Inches(2.5))
    add_textbox(
        slide,
        Inches(0.5),
        Inches(4.5),
        Inches(9.0),
        Inches(2.5),
        [
            "Preprocessing: dedup → label map → undersample balance → stratified split → TF–IDF→SVD-500→StandardScaler (fit on development only).",
            "Mean claim length ≈ 8.11 (factual) vs 8.07 (non-factual) on balanced 4k.",
        ],
        size_pt=13,
    )

    # Slide 9 Methodology block diagram (textual flow + separability figs)
    slide = prs.slides[9]
    add_textbox(
        slide,
        Inches(0.6),
        Inches(2.5),
        Inches(9.0),
        Inches(1.4),
        [
            "FEVER CSV → Balance/Split → Embeddings (TF–IDF/MiniLM/BERT/RoBERTa/T5)",
            "→ Base classifiers (17-suite OOF) → Meta learner → Holdout metrics / SHAP / Stats / Word clouds",
        ],
        size_pt=14,
    )
    add_picture_fit(slide, FIG_COURSE / "separability_pca2d.png", Inches(0.5), Inches(4.0), Inches(4.5), Inches(2.8))
    add_picture_fit(slide, FIG_COURSE / "separability_lda1d.png", Inches(5.2), Inches(4.0), Inches(4.4), Inches(2.8))

    # Slide 10 Methodology details
    slide = prs.slides[10]
    add_textbox(
        slide,
        Inches(0.55),
        Inches(1.9),
        Inches(9.0),
        Inches(5.0),
        [
            "Normal stacking: OOF base probabilities → top-3 validation metas → best holdout meta.",
            "Cross-fold stacking: F1–F5 complementary Base/Meta roles; exchange E0=0%, E1=10%, E2=25%, E3=40%.",
            "Dimensionality: TruncatedSVD@500 (4k explains ≈46.3% variance); correlation of top SVD comps ≈0.021 mean |r|.",
            "Class separability: PCA silhouette ≈0.001 (heavy overlap); LDA Fisher ratio ≈0.473.",
            "Explainability: SHAP LinearExplainer on sparse TF–IDF Logistic Regression; models saved as .joblib.",
            "Stats: one-/two-proportion Z, Welch t, Mann–Whitney, McNemar FP vs FN, χ², Wilson & bootstrap CIs.",
        ],
        size_pt=14,
    )

    # Slide 11 Results figures/tables
    slide = prs.slides[11]
    add_textbox(
        slide,
        Inches(0.5),
        Inches(2.45),
        Inches(9.0),
        Inches(1.5),
        [
            "Best holdout Acc: 0.6657 (67k Sentence-T5, normal stacking, LogReg meta). CF T5: 0.6625.",
            "Demo LogReg (4k): Train/Val/Test Acc = 0.887 / 0.530 / 0.558 (shows overfitting risk of sparse TF–IDF).",
            "67k T5 normal train_dev Acc 0.6581 → holdout 0.6657 (stable generalization).",
        ],
        size_pt=13,
    )
    add_picture_fit(slide, FIG_COURSE / "shap_top_features.png", Inches(0.3), Inches(4.0), Inches(4.7), Inches(2.9))
    add_picture_fit(slide, FIG_STATS / "67k" / "confusion_matrix_67k.png", Inches(5.1), Inches(4.0), Inches(4.5), Inches(2.9))

    # Slide 12 Inference
    slide = prs.slides[12]
    add_textbox(
        slide,
        Inches(0.7),
        Inches(2.5),
        Inches(8.6),
        Inches(4.5),
        [
            "Claim-only accuracy is highly above chance (67k CF T5: Z=37.67, Wilson CI [0.6545, 0.6705]).",
            "Meta scores separate classes strongly (Welch t, Cohen’s d ≈ −0.83 on 67k).",
            "Longer claims have higher error on 67k (Mann–Whitney p=6.6×10⁻⁹); not significant on 4k.",
            "Normal vs cross-fold Acc deltas are not significant after Holm correction; CF helps most on weak 4k TF–IDF.",
            "SHAP highlights surface/template cues (e.g., “was born”, “film”) — claim-only bias.",
            "2D PCA overlap explains why ensembles/stacking are needed.",
        ],
        size_pt=14,
    )

    # Slide 13 Limitations / future
    slide = prs.slides[13]
    add_textbox(
        slide,
        Inches(0.6),
        Inches(2.4),
        Inches(8.8),
        Inches(4.5),
        [
            "Limitations: binary claim-only ≠ official FEVER score; Supported/Refuted collapsed; FEVER-train only.",
            "Paired McNemar across all normal vs CF embedders needs per-ID prediction exports for every cell.",
            "Future: multi-seed nested CV; cross-dataset (LIAR/AVeriTeC); evidence-aware contrast baselines.",
            "Future: stronger UI demo wrapping the saved .joblib models.",
        ],
        size_pt=15,
    )

    # Slide 14 Conclusion
    slide = prs.slides[14]
    add_textbox(
        slide,
        Inches(0.6),
        Inches(2.4),
        Inches(8.8),
        Inches(4.5),
        [
            "Delivered a complete 23CSE301 ML project: EDA, SVD/PCA/LDA, supervised+ensemble stacking, SHAP, stats, word clouds.",
            "Best authentic holdout accuracy 0.6657 on balanced 67k with Sentence-T5 stacking.",
            "Cross-fold stacking is most useful in small-data / weaker-feature settings.",
            "All reported numbers are from project artifacts — no fabricated metrics.",
        ],
        size_pt=15,
    )

    # Slide 15 References
    slide = prs.slides[15]
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip().startswith("[1]"):
            clear_and_bullets(
                shape,
                [
                    "[1] J. Thorne et al., “FEVER: a Large-scale Dataset for Fact Extraction and VERification,” NAACL-HLT, 2018.",
                    "[2] T. Schuster et al., “Towards Debiasing Fact Verification Models,” EMNLP, 2019.",
                    "[3] W. Y. Wang, “Liar, Liar Pants on Fire,” ACL, 2017.",
                    "[4] D. H. Wolpert, “Stacked Generalization,” Neural Networks, 1992.",
                    "[5] R. Aly et al., “FEVEROUS,” NeurIPS Datasets & Benchmarks, 2021.",
                    "[6] Project artifacts: results_stacking_17/MASTER_stacking_17.xlsx; statistical_validation/; course_package/.",
                ],
                size_pt=12,
            )

    # Slide 16 Thank you — add team line
    slide = prs.slides[16]
    add_textbox(
        slide,
        Inches(1.0),
        Inches(5.0),
        Inches(8.0),
        Inches(1.5),
        [
            "Shasank Dahal · B Sai Harshavardhan · Velagapudi Ruthvika",
            "Guide: Dr. Debanjali Bhattacharya  |  23CSE301 Machine Learning",
        ],
        size_pt=14,
    )


def main():
    prs = Presentation(str(TEMPLATE))
    fill_title_slide(prs)
    fill_content_slides(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    OUT_PKG.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PKG))
    print(f"Wrote {OUT}")
    print(f"Wrote {OUT_PKG}")


if __name__ == "__main__":
    main()
