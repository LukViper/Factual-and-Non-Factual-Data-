# 23CSE301 Term Project — Submission Package

**Course:** 23CSE301 Machine Learning  
**Faculty guide:** Dr. Debanjali Bhattacharya  
**Team:**
| Name | Register Number |
|------|-----------------|
| Shasank Dahal | BL.SC.U4CSE24257 |
| B Sai Harshavardhan | BL.SC.U4CSE24206 |
| Velagapudi Ruthvika | BL.SC.U4CSE24255 |

## Checklist from `23CSE301_Term Project` brief

| # | Requirement | Location |
|---|-------------|---------|
| 1 | Final report (soft copy) | `docs/FEVER_Statistical_Evaluation_Report.pdf` (+ `.tex`) |
| 2 | Coversheet for hard copy | `docs/FEVER_Project_Coversheet.pdf` |
| 3 | Presentation PPT/PDF | **`docs/FEVER_Project_Presentation.pptx`** (from official template `docs/presentatiom/Template Presentation.pptx`); PDF copy also in package |
| 4 | Code — all files | Repository root (`stacking_17/`, `cross_fold_stacking/`, `fever_easy.py`, …) |
| 5 | Data + source link | `docs/submission_package/data/` (`DATA_SOURCE.md`, samples). Full CSV ≈22 MB < 50 MB |
| 6 | Saved models for demo | `docs/submission_package/models/*.joblib` |
| 7 | TurnItIn | Upload the report PDF |
| 8 | Hard copy | Print report + coversheet on top; staple/string (no plastic binder) |
| 9 | Course End Survey / TLP | Each member on Shikshak portal |

## Evaluation components covered

1. Problem understanding / motivation — Report Ch.1, Presentation slides 1–2  
2. Literature + objectives — Report Ch.2, Presentation  
3. Data exploration / preprocessing — Report Ch.4, `figures/course/eda_*`  
4. Model training / evaluation + class separability — Report Ch.4–8, MASTER workbook  
5. Dimensionality + correlation plots — Report Ch.4, `figures/course/dim_*`  
6. Explainability (SHAP) — Report Ch.5 & Ch.8, `figures/course/shap_*`

## Quick demo (load pickle)

```bash
cd /home/luk_viper/ML
python docs/submission_package/demo_predict.py "The Moon is made of cheese."
```

## Regenerate analysis artifacts

```bash
python -m stacking_17.prepare_course_package_artifacts
python -m stacking_17.statistical_validation_report
```
