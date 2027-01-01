# Reproduction Study: FeatureX & CWFVC (Malik & Jothimani, 2024)

This repository contains a complete, reproducible Python and Google Colab implementation of:

> **Malik, S., & Jothimani, K. (2024).** *Enhancing Student Success Prediction with FeatureX: A Fusion Voting Classifier Algorithm with Hybrid Feature Selection.* Education and Information Technologies, 29, 8741–8791.  
> DOI: https://doi.org/10.1007/s10639-023-12139-z

Built as a genuine, transparent reproduction for an undergraduate Machine Learning survey project.

---

## Project Structure

```text
Mltask/
├── data/
│   ├── student-por.csv                    # Exact UCI Portuguese dataset (649 × 33)
│   └── uci_raw/                           # Original extracted UCI archive + student.txt
├── notebooks/
│   └── FeatureX_CWFVC_Reproduction.ipynb  # Self-contained Google Colab notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                   # Loading, verification, LabelEncoder, G3>=10, 70:30 split
│   ├── feature_selection.py               # CHI, FI, RFE, CHI+FI+RFE+FT, FeatureX (Algorithm 1)
│   ├── models.py                          # DT, NB, SVM, NN, KNN + GridSearchCV + CWFVC (Algorithm 2)
│   ├── evaluation.py                      # TP/TN/FP/FN, Accuracy, Precision, Recall, Spec, F1, Err, Kappa, CM
│   ├── plotting.py                        # 300-DPI Matplotlib/Seaborn figures
│   └── run_experiments.py                 # Main experiment runner (all tables, ablations, stability)
├── results/                               # All CSV and JSON experimental outputs
├── figures/                               # All 9 generated charts & confusion matrices
├── logs/
│   └── experiment_run.log                 # Timestamped execution log
├── requirements.txt
├── README.md
└── REPRODUCTION_REPORT.md                 # Full 8-section reproduction report & paper audit
```

---

## Quick Start (Local)

1. **Install dependencies** (Python 3.10+ recommended; tested on Python 3.14.6):
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify the dataset** is present at `data/student-por.csv` (already included from the official UCI repository: https://archive.ics.uci.edu/static/public/320/student+performance.zip).

3. **Run the full reproduction pipeline:**
   ```bash
   python -m src.run_experiments
   ```
   Runtime is ~3 minutes on a typical laptop CPU. Outputs are written to `results/`, `figures/`, and `logs/experiment_run.log`.

---

## Quick Start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `notebooks/FeatureX_CWFVC_Reproduction.ipynb`.
3. Click **Runtime → Run all**.  
   The notebook automatically downloads `student-por.csv` directly from UCI if it is not found locally, so no manual data upload is required.

---

## Key Headline Results (Full 649-Student Stratified 70:30 Test Set)

| Model | Original Accuracy (Table 11 Avg) | Reproduced Accuracy | Diff | Original F1 | Reproduced F1 | Original Spec | Reproduced Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| KNN | 0.6815 | 0.8718 | +0.1903 | 0.6677 | 0.9263 | 0.7231 | 0.4333 |
| NN | 0.6967 | 0.8974 | +0.2007 | 0.6835 | 0.9390 | 0.7383 | 0.7000 |
| SVM | 0.7108 | 0.8872 | +0.1764 | 0.6986 | 0.9317 | 0.7515 | 0.7667 |
| DT | 0.7245 | 0.9026 | +0.1781 | 0.7129 | 0.9412 | 0.7648 | 0.8000 |
| NB | 0.7392 | 0.8154 | +0.0762 | 0.7287 | 0.8846 | 0.7781 | 0.7000 |
| DT-SVM | 0.8165 | 0.9282 | +0.1117 | 0.8111 | 0.9576 | 0.8457 | 0.7667 |
| NB-KNN | 0.7634 | 0.8462 | +0.0828 | 0.7544 | 0.9080 | 0.8005 | 0.5667 |
| DT-SVM-KNN | 0.7827 | 0.9282 | +0.1455 | 0.7747 | 0.9581 | 0.8189 | 0.7000 |
| NB-NN-DT | 0.8697 | 0.8872 | +0.0175 | 0.8673 | 0.9321 | 0.8897 | 0.7333 |
| SVM-NB-KNN | 0.8405 | 0.8821 | +0.0416 | 0.8363 | 0.9301 | 0.8672 | 0.6333 |
| **FeatureX-CWFVC** | **0.9076** | **0.9128** | **+0.0052** | **0.9068** | **0.9477** | **0.9176** | **0.8000** |

Across **10 random stratified 70:30 splits**, `FeatureX-CWFVC` achieved the highest mean Accuracy (**0.9333 ± 0.0160**) and F1 (**0.9609 ± 0.0094**), confirming its strong consistency when using `G1` and `G2`.

See **`REPRODUCTION_REPORT.md`** for the complete analysis, methodology audit, paper inconsistencies, ablations (including what happens without `G1`/`G2`), and honest limitations.

---

## Reproduction Status

**Partial / Methodological Reproduction** (not exact bit-for-bit reproduction). All core algorithms (`FeatureX`, `CWFVC`, 5 base classifiers, `GridSearchCV`, 5 ensemble baselines, and evaluation metrics) are implemented from the paper and executed on the exact UCI `student-por.csv` dataset. However, key unspecified details and internal contradictions in the original publication (documented in `REPRODUCTION_REPORT.md`) prevent exact replication of every published table cell.
