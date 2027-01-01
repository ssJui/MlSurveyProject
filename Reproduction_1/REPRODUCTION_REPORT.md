# Reproduction Report: *Enhancing Student Success Prediction with FeatureX: A Fusion Voting Classifier Algorithm with Hybrid Feature Selection*

**Original Paper:** Saleem Malik & K. Jothimani (2024). *Education and Information Technologies*, 29, 8741–8791.  
**DOI:** `https://doi.org/10.1007/s10639-023-12139-z`  
**Reproduction Classification:** **Partial / Methodological Reproduction** (honestly documented below)  
**Environment:** Python 3.14.6 | NumPy 2.5.5 | Pandas 3.1.2 | Scikit-learn 1.10.0 | SciPy 1.18.1 | Matplotlib 3.11.2 | Seaborn 0.13.2 | Windows 11  
**Execution Log:** [experiment_run.log](file:///d:/3_2/ML/Mltask/logs/experiment_run.log) (total runtime: **193.34 s**)

---

## 1. Original Research Methodology

### 1.1 Research Objectives
Malik & Jothimani (2024) aim to improve Educational Data Mining (EDM) for predicting student academic success (Pass vs. Fail) and identifying at-risk students early by proposing two components:
1. **FeatureX (Algorithm 1):** A hybrid feature-selection algorithm combining filter-based (Chi-Square), tree/model-based (Feature Importance), and wrapper-based (Recursive Feature Elimination) selectors with Frequency Threshold (FT) filtering and Modified Intersection (MI).
2. **CWFVC (Algorithm 2):** The Confidence-Weighted Fusion Voting Classifier, which evaluates four feature selection techniques (`CHI`, `FI`, `RFE`, `FeatureX`) across multiple ML classifiers using K-fold cross-validation, ranks them via a modified Confidence Measure, selects the best feature subset and top-performing classifiers, and fuses them with a voting classifier.

### 1.2 FeatureX Hybrid Feature Selection (Algorithm 1, pp. 8754–8763)
- **Chi-Square Coefficient (Section 3.1, Eq. 1):** Measures association between categorical/non-negative predictor $a_i$ and target class $C$:
  $$\chi^2(a_i, C) = \sum \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
- **Feature Importance (Section 3.2, Eq. 2):** Measures Gini impurity reduction across dataset splits:
  $$\text{Impurity Reduction}(a_i) = P(a_i)\cdot\text{gini}(D) - \sum_j P(a_j)\cdot\text{gini}(D_j)$$
- **Recursive Feature Elimination (Section 3.4, Eq. 3):** Iteratively trains a predictive model and removes the least important features:
  $$\text{RFE}(F, C) = \arg\max \{\text{Perf}(M(F), C)\}$$
- **Frequency Threshold (FT = 0.1) & Modified Intersection (Section 3.5, Eq. 4):**
  $$\text{MI} = \text{FilterByFrequency}(\text{Union}(\text{ChiSquareTop}, \text{FeatureImportanceTop}, \text{RFETop}))$$
  Algorithm 1 initializes empty set $I$, collects top features $\ge \text{FT}$ from CHI ($a_{\text{top}}$), FI ($a_1$), and RFE ($a_2$), merges them into $F$, counts each feature's frequency in $F$, filters features meeting FT, and updates $I \leftarrow I \cap F$.

### 1.3 CWFVC Algorithm & Mathematical Operations (Algorithm 2, pp. 8763–8766)
1. Apply preprocessing to the training dataset $D = \{(x_i, y_i)\}$.
2. Apply four FS algorithms: `CHI`, `FI`, `RFE`, and `FeatureX`.
3. Rank selected features by weight descending.
4. Train classifiers `{KNN, SVM, DecisionTree, Neural Network, Naive Bayes}` on each feature subset using K-fold cross-validation, collecting Accuracy, Recall, Precision, F1-score, and Cohen's Kappa.
5. Compute the **Modified Confidence Measure** (Step 7, p. 8764 & p. 8766) with weights $W = [0.6, 0.1, 0.1, 0.1, 0.1]$:
   $$\text{CM}_i = \frac{0.6 \cdot \text{Precision}_i + 0.1 \cdot \text{Recall}_i + 0.1 \cdot \text{Accuracy}_i + 0.1 \cdot F_{1,i} + 0.1 \cdot \kappa_i}{\sum W}$$
6. Pick the FS method with highest CM (`best_fs_index = argmax(Confidence)`).
7. Select top classifiers from CV and combine them with `VotingClassifier(best_classifiers[:...])` using equal weights to predict on the test set.

*(Note: Section 3.7 Eq. 5 separately defines a feature-weight Confidence Measure, $\text{CM} = \sum(\text{Feature Weight}\cdot\text{Feature Importance}) / \sum\text{Feature Importance}$, which is not actually used in Algorithm 2 Step 7.)*

### 1.4 Machine Learning Classifiers & Evaluation Setup
- **5 Core Classifiers (Section 5.3–5.4):** Decision Tree (DT), Naive Bayes (NB), Support Vector Machine (SVM), Neural Network (NN), K-Nearest Neighbors (KNN). *(Note: Abstract and p. 8765 prose also mention Random Forest, whereas Section 5.3, Algorithm 2, Table 10, and Table 11 use Neural Network instead.)*
- **5 Ensemble Baselines (Table 11):** `DT-SVM`, `NB-KNN`, `DT-SVM-KNN`, `NB-NN-DT`, `SVM-NB-KNN`.
- **Tuning (Section 5.5):** Grid search with cross-validation (exact parameter grids NOT reported).
- **Split (Section 5.2):** 70% training / 30% testing.
- **Metrics (Section 5.6, Eq. 6–11):** Accuracy, Precision, Recall (Sensitivity), Specificity (TNR), F1-score, Error Rate, plus TP/TN/FP/FN, Cohen's Kappa, Confidence Measure, and processing time (seconds).

### 1.5 Unspecified Details & Internal Inconsistencies Found in the Paper
A careful line-by-line audit of Malik & Jothimani (2024) revealed **10 significant omissions or internal contradictions**:

1. **Missing `G3` Pass/Fail threshold:** The paper states binary classification (Pass/Fail) and lists `G3` (0–20) as the final grade, but never states the numeric cutoff. We use the standard Portuguese grading threshold `G3 >= 10` (Cortez & Silva, 2008).
2. **Missing hyperparameter grids & architectures:** No `GridSearchCV` grids, winning hyperparameters, SVM kernel, NN hidden layers, KNN $k$, DT criterion/depth, NB variant (Gaussian vs. Multinomial), or random seed are reported.
3. **Missing `K` for K-fold CV & voting rule:** Algorithm 2 never specifies `K` (we use `K = 5` stratified) or hard vs. soft voting (we test both).
4. **Algorithm 1 `FT = 0.1` normalization ambiguity:** Raw $\chi^2$ scores span ~0–500 while Gini importances sum to 1 and RFE yields integer ranks. Also, across 3 selectors, a feature's normalized frequency is in $\{1/3, 2/3, 1.0\}$, so literal `freq >= 0.1` retains *every* union feature.
5. **Algorithm 1 naming drift:** `MI` is called *Modified Intersection* in Section 3.5 / p. 8773, but *Mutual Information (MI)* on pp. 8775 and 8784. `FT` is called *Frequency Threshold* in Section 3.3 / Algorithm 1, but *Feature Transformation (FT)* on pp. 8775–8776.
6. **Algorithm 2 Step 10 vs. Step 11 contradiction:** Step 10 states "select the top **three** best performing classifiers", while Step 11 writes `VotingClassifier(best_classifiers[:5])` ("top **five** ... with equal weights").
7. **Tables 5 and 6 are identical:** Every single cell in Table 6 (*Precision*) is identical to Table 5 (*Accuracy*) — e.g., CHI 100–600 is `70.4, 77.1, 50.3, 56.1, 63.5, 77.0` in both tables.
8. **Table 4 mathematical anomalies:** For CHI and FI, `True Positive == False Positive` in every row (e.g., `0.661` and `0.661`). `F-Score` is far lower than both Sensitivity and Specificity (e.g., FeatureX at 600: Sens = `0.987`, Spec = `0.969`, F-Score = `0.213`).
9. **Table 9 duplication & count mismatch:** `CHI` and `FI` list the exact same 20 feature strings with `reason` duplicated (19 unique). The text (p. 8778) claims `CHI, FI and RFE with FT` selected 20 features, whereas Table 9 lists 15. Also, `Dalc` and `Walc` definitions are swapped in Table 3 relative to the original UCI documentation.
10. **Table 11 runtime average & typo:** Row `DT-SVM (100)` prints `.8600` and `913` (missing `0.`). For `FeatureX-CWFVC`, the five sample-size rows report times `14, 19, 28, 36, 48` s (true arithmetic mean = **29.0 s**), yet the table's bold **Average** row reports **81 s**.
11. **Data & code availability:** Both are listed as *"available upon reasonable request"* (p. 8787); no public repository is provided.

---

## 2. Dataset and Preprocessing

We located and verified the exact dataset described in Section 5.1 & Table 3 of the paper:
- **Source:** UCI Machine Learning Repository — *Student Performance Dataset* (`student-por.csv`, Portuguese language course), Cortez & Silva (2008).  
  Download URL: `https://archive.ics.uci.edu/static/public/320/student+performance.zip`
- **Verified Shape:** **649 rows × 33 columns** (32 predictor attributes + `G3` target).
- **Missing Values:** **0**.
- **Schools:** `GP` (Gabriel Pereira: 423 students), `MS` (Mousinho da Silveira: 226 students).
- **Grade `G3` Statistics:** Range `[0, 19]`, mean `11.91`, std `3.23`.
- **Binary Target (`G3 >= 10`):**
  - **Pass (`1`):** 549 students (**84.6%**)
  - **Fail (`0`):** 100 students (**15.4%**)
  - *Imbalance warning:* Because 84.6% pass, predicting all students as Pass already achieves 84.6% accuracy! Thus **Specificity (TNR)** and **Kappa** are critical to evaluate whether a model truly identifies failing (at-risk) students.
- **Preprocessing (`src/preprocessing.py`):**
  - All 17 nominal/binary attributes encoded with `sklearn.preprocessing.LabelEncoder` (matching Section 5.2).
  - `G1` and `G2` **retained** in the primary experiments because Table 9 of the paper explicitly selects `G1` and `G2`.
  - **Stratified 70:30 split** (`random_state=42`): Train = 454 (384 Pass, 70 Fail), Test = 195 (165 Pass, 30 Fail).
  - **Leakage prevention:** Feature selection and `StandardScaler` (inside `Pipeline`s for `KNN`, `SVM`, `NN`) are fit strictly on the training set.

See Figure: [01_target_distribution.png](file:///d:/3_2/ML/Mltask/figures/01_target_distribution.png).

---

## 3. Implementation Details

All code is modular, documented, and verified in both CLI and Google Colab:

| Module | Purpose |
|---|---|
| [preprocessing.py](file:///d:/3_2/ML/Mltask/src/preprocessing.py) | Dataset download verification, `LabelEncoder`, `G3 >= 10`, stratified 70:30 split, Table 9 exact feature dictionary |
| [feature_selection.py](file:///d:/3_2/ML/Mltask/src/feature_selection.py) | Min-max normalized `CHI`, `FI` (RF Gini), `RFE` (DT, $k=14$), `CHI_FI_RFE_FT`, and `FeatureX` (Algorithm 1) |
| [models.py](file:///d:/3_2/ML/Mltask/src/models.py) | `KNN`, `NN` (`MLPClassifier`), `SVM` (`SVC`), `DT`, `NB` (`GaussianNB`), `GridSearchCV`, 5 ensemble baselines, and `CWFVCModel` (Algorithm 2) |
| [evaluation.py](file:///d:/3_2/ML/Mltask/src/evaluation.py) | Confusion matrix metrics (Eq. 6–11), Cohen's Kappa, and modified Confidence Measure (weights `[0.6, 0.1, 0.1, 0.1, 0.1]`) |
| [plotting.py](file:///d:/3_2/ML/Mltask/src/plotting.py) | 9 publication-ready figures saved at 300 DPI |
| [run_experiments.py](file:///d:/3_2/ML/Mltask/src/run_experiments.py) | End-to-end experiment runner logging everything to [experiment_run.log](file:///d:/3_2/ML/Mltask/logs/experiment_run.log) |
| [FeatureX_CWFVC_Reproduction.ipynb](file:///d:/3_2/ML/Mltask/notebooks/FeatureX_CWFVC_Reproduction.ipynb) | Self-contained Google Colab notebook (auto-downloads `student-por.csv`) |

### Selected Feature Subsets vs. Paper Table 9 (`results/table9_selected_features.csv`)

| Method | Reproduced Count | Paper Table 9 Count | Overlap with Table 9 | Reproduced Selected Features |
|---|---:|---:|---:|---|
| `CHI` | 19 | 19 unique (20 w/ dup) | **12 / 19** | `failures, G2, G1, absences, school, reason, Medu, Walc, Dalc, higher, studytime, Fedu, goout, freetime, Mjob, romantic, address, guardian, sex` |
| `FI` | 19 | 19 unique (20 w/ dup) | **13 / 19** | `G2, G1, failures, absences, Walc, school, higher, goout, famrel, freetime, Medu, age, Fedu, health, Dalc, reason, traveltime, studytime, Mjob` |
| `RFE` | 14 | 14 | **9 / 14** | `G2, G1, Walc, Dalc, absences, studytime, goout, health, Fedu, failures, Mjob, famsize, freetime, traveltime` |
| `CHI_FI_RFE_FT` | 15 | 15 | **11 / 15** | `G2, G1, failures, absences, Walc, goout, freetime, Fedu, Dalc, studytime, Mjob, health, traveltime, famsize, higher` |
| `FeatureX` | 7 | 10 | **4 / 10** | `G2, G1, failures, absences, Walc, goout, school` |

**FeatureX FT Sensitivity (`results/featurex_ft_sensitivity.json`):**
- Literal normalized frequency $\ge 0.1$ ($\ge 1/3$, no cap): **16 features**
- Consensus $\ge 2/3$ (cap 10, used as primary `FeatureX`): **7 features**
- Strict intersection ($3/3$ selectors agree): **4 features** (`G2, G1, failures, absences`)

Notice that all four selectors agree on **`G2`, `G1`, `failures`, and `absences`** as the strongest predictors of final grade `G3`.

### Tuned Hyperparameters (`GridSearchCV`, 5-fold stratified, `scoring='f1'`)

| Classifier | Full 32 Features (`best_hyperparameters.json`) | FeatureX 7 Features (`best_hyperparameters_featurex.json`) |
|---|---|---|
| `KNN` | `n_neighbors=3, weights='uniform'` | `n_neighbors=7, weights='uniform'` |
| `NN` (`MLPClassifier`) | `hidden_layer_sizes=(64,), alpha=0.1, lr=0.001` | `hidden_layer_sizes=(32,), alpha=0.1, lr=0.001` |
| `SVM` (`SVC`) | `C=1.0, kernel='linear', gamma='scale'` | `C=0.5, kernel='linear', gamma='scale'` |
| `DT` | `criterion='entropy', max_depth=3, min_samples_split=2` | `criterion='entropy', max_depth=3, min_samples_split=2` |
| `NB` (`GaussianNB`) | `var_smoothing=1e-9` | `var_smoothing=1e-9` |

---

## 4. Experimental Setup
1. **Primary Benchmark:** Full 649-student dataset, stratified 70:30 split (454 train / 195 test, `random_state=42`).
2. **Table 10 Reproduction:** All 5 FS techniques + exact `FeatureX_Table9` subset evaluated across `KNN`, `NN`, `SVM`, `DT`, `NB`.
3. **CWFVC Variants (Algorithm 2):** Tested AutoFS (choosing the winning FS by mean 5-fold CV CM), forced `FeatureX`, forced `FeatureX_Table9`, Top-3 vs. Top-5 classifiers, hard vs. soft voting, and equal vs. CM-weighted voting.
4. **Sample-Size Scaling:** Stratified subsamples of `100, 200, 300, 400, 500, 600` (Tables 4–7) and `100, 200, 300, 400, 500` (Table 11), each with a 70:30 split.
5. **Diagnostic Ablations:** (a) Excluding prior grades `G1` and `G2`, (b) Scaled vs. unscaled `KNN`, `SVM`, `NN`.
6. **Multi-Seed Stability:** 10 random stratified 70:30 splits (`seeds = [0, 7, 13, 21, 42, 77, 100, 123, 2024, 2025]`) with FeatureX re-run inside each seed's training set.

---

## 5. Reproduced Results

### 5.1 CWFVC Auto-Selection of Best Feature Selection Method (Algorithm 2 Steps 7–8)
Using the paper's exact weights `[0.6, 0.1, 0.1, 0.1, 0.1]`, the mean 5-fold CV Confidence Measure on `X_train` was:
- **`FeatureX`: `0.9219` (Winner!)**
- `CHI`: `0.9066`
- `FI`: `0.9035`
- `RFE`: `0.9030`

### 5.2 CWFVC Variants Summary (`results/cwfvc_variants_summary.csv`)

| Variant | FS Used | Top Classifiers | Accuracy | Precision | Recall | Specificity | F1 | Error Rate | Fit Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CWFVC_AutoFS_Top3_Soft_Eq` | FeatureX (7) | NB, SVM, NN | 0.9128 | 0.9625 | 0.9333 | 0.8000 | 0.9477 | 0.0872 | 19.24 |
| `CWFVC_AutoFS_Top5_Soft_Eq` | FeatureX (7) | NB, SVM, NN, DT, KNN | 0.9128 | 0.9625 | 0.9333 | 0.8000 | 0.9477 | 0.0872 | 14.29 |
| `CWFVC_AutoFS_Top3_Hard_Eq` | FeatureX (7) | NB, SVM, NN | **0.9179** | **0.9627** | 0.9394 | **0.8000** | **0.9509** | **0.0821** | 13.76 |
| `CWFVC_AutoFS_Top3_Soft_CMW` | FeatureX (7) | NB, SVM, NN | 0.9128 | 0.9625 | 0.9333 | 0.8000 | 0.9477 | 0.0872 | 11.14 |
| `FeatureX_CWFVC_Top3_Soft_Eq` | FeatureX (7) | NB, NN, SVM | 0.9128 | 0.9625 | 0.9333 | 0.8000 | 0.9477 | 0.0872 | 2.04 |
| `FeatureX_CWFVC_Top3_Hard_Eq` | FeatureX (7) | NB, NN, SVM | 0.9077 | 0.9623 | 0.9273 | 0.8000 | 0.9444 | 0.0923 | 1.91 |
| `FeatureX_T9_CWFVC_Top3_Soft_Eq` | Table 9 (10) | SVM, NN, NB | 0.9077 | 0.9401 | **0.9515** | 0.6667 | 0.9458 | 0.0923 | 3.02 |

All CWFVC variants consistently landed in **0.9077–0.9179** accuracy (and **0.9444–0.9509** F1), regardless of Top-3 vs. Top-5 or equal vs. CM-weighting.

### 5.3 Multi-Seed Stability (10 Stratified 70:30 Splits, `results/multiseed_stability_summary.csv`)

| Model | Accuracy (mean ± std) | Precision (mean ± std) | Recall (mean ± std) | Specificity (mean ± std) | F1 (mean ± std) | Error Rate (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| **`FeatureX-CWFVC`** | **0.9333 ± 0.0160** | 0.9542 ± 0.0140 | **0.9679 ± 0.0162** | 0.7433 ± 0.0832 | **0.9609 ± 0.0094** | **0.0667 ± 0.0160** |
| `DT` | 0.9226 ± 0.0200 | 0.9486 ± 0.0163 | 0.9612 ± 0.0317 | 0.7100 ± 0.0994 | 0.9544 ± 0.0125 | 0.0774 ± 0.0200 |
| `NB-NN-DT` | 0.9226 ± 0.0159 | 0.9497 ± 0.0096 | 0.9594 ± 0.0187 | 0.7200 ± 0.0571 | 0.9544 ± 0.0098 | 0.0774 ± 0.0159 |
| `SVM` | 0.9144 ± 0.0223 | 0.9451 ± 0.0136 | 0.9545 ± 0.0267 | 0.6933 ± 0.0813 | 0.9495 ± 0.0136 | 0.0856 ± 0.0223 |
| `NN` | 0.9123 ± 0.0124 | 0.9375 ± 0.0098 | 0.9606 ± 0.0167 | 0.6467 ± 0.0613 | 0.9488 ± 0.0076 | 0.0877 ± 0.0124 |
| `KNN` | 0.8692 ± 0.0117 | 0.8904 ± 0.0084 | 0.9642 ± 0.0112 | 0.3467 ± 0.0571 | 0.9258 ± 0.0067 | 0.1308 ± 0.0117 |
| `NB` | 0.8682 ± 0.0279 | **0.9545 ± 0.0121** | 0.8867 ± 0.0332 | **0.7667 ± 0.0648** | 0.9190 ± 0.0183 | 0.1318 ± 0.0279 |

### 5.4 Ablation: Effect of Prior-Period Grades (`G1`, `G2`) (`results/ablation_prior_grades.csv`)

| Model | Accuracy (With `G1`/`G2`) | Accuracy (Without `G1`/`G2`) | Drop | Specificity (With `G1`/`G2`) | Specificity (Without `G1`/`G2`) |
|---|---:|---:|---:|---:|---:|
| `FeatureX-CWFVC` | 0.9128 | 0.8051 | −0.1077 | 0.8000 | **0.3333** |
| `DT` | 0.9026 | 0.7692 | −0.1333 | 0.8000 | **0.3000** |
| `NN` | 0.8974 | 0.8103 | −0.0872 | 0.7000 | **0.3000** |
| `SVM` | 0.8872 | 0.8359 | −0.0513 | 0.7667 | **0.1333** |
| `KNN` | 0.8718 | 0.8205 | −0.0513 | 0.4333 | **0.2333** |
| `NB` | 0.8154 | 0.7744 | −0.0410 | 0.7000 | **0.4333** |

**Key Insight:** Without `G1` and `G2`, FeatureX switches to `['failures', 'absences', 'school', 'higher', 'Walc', 'freetime', 'Fedu', 'age', 'Dalc', 'famrel']`. Accuracy drops below the 84.6% majority-class baseline, and **Specificity collapses to 0.13–0.43** — meaning models miss 57–87% of failing students!

### 5.5 Ablation: Scaling (`StandardScaler`) (`results/ablation_scaling.csv`)
On this specific split, scaling slightly helped SVM stay identical (`0.8872`) and NN stay identical (`0.8974`), while unscaled KNN happened to score slightly higher (`0.8974` vs. `0.8718`) because `G1`/`G2` naturally have larger numeric range (`0–20`) than ordinal/binary attributes (`0–1` or `1–5`), acting as implicit feature weighting!

---

## 6. Comparison with Original Paper Results

### 6.1 Full 649-Student 70:30 Test Set vs. Paper Table 11 Averages

| Evaluation Metric | Model | Original Paper Result | Reproduced Result | Difference (Repro − Orig) |
|---|---|---:|---:|---:|
| Accuracy | `FeatureX-CWFVC` | 0.9076 | **0.9128** | **+0.0052** |
| F1-score | `FeatureX-CWFVC` | 0.9068 | **0.9477** | **+0.0409** |
| Precision | `FeatureX-CWFVC` | 0.9163 | **0.9625** | **+0.0462** |
| Recall | `FeatureX-CWFVC` | 0.8975 | **0.9333** | **+0.0358** |
| Specificity | `FeatureX-CWFVC` | 0.9176 | 0.8000 | −0.1176 |
| Error Rate | `FeatureX-CWFVC` | 0.0924 | **0.0872** | **−0.0052** |
| Accuracy | `NB-NN-DT` | 0.8697 | 0.8872 | +0.0175 |
| Accuracy | `SVM-NB-KNN` | 0.8405 | 0.8821 | +0.0416 |
| Accuracy | `DT-SVM` | 0.8165 | 0.9282 | +0.1117 |
| Accuracy | `DT-SVM-KNN` | 0.7827 | 0.9282 | +0.1455 |
| Accuracy | `NB-KNN` | 0.7634 | 0.8462 | +0.0828 |
| Accuracy | `NB` | 0.7392 | 0.8154 | +0.0762 |
| Accuracy | `DT` | 0.7245 | 0.9026 | +0.1781 |
| Accuracy | `SVM` | 0.7108 | 0.8872 | +0.1764 |
| Accuracy | `NN` | 0.6967 | 0.8974 | +0.2007 |
| Accuracy | `KNN` | 0.6815 | 0.8718 | +0.1903 |

*Full 11-model comparison across all metrics is in [table11_comparison_full_649.csv](file:///d:/3_2/ML/Mltask/results/table11_comparison_full_649.csv), and Table 10 cell-by-cell comparison is in [table10_comparison.csv](file:///d:/3_2/ML/Mltask/results/table10_comparison.csv).*

### 6.2 Feature Selection Processing Time (Table 8)

| FS Method | Original Paper (s) | Reproduced (s) | Note |
|---|---:|---:|---|
| `CHI` | 66.1 | 0.0154 | Over 4,000× faster on modern scikit-learn CPU |
| `FI` | 66.7 | 0.3107 | 100-tree Random Forest |
| `RFE` | 60.6 | 0.0827 | Decision Tree RFE |
| `CHI_FI_RFE_FT` | 55.7 | 0.4985 | Sum of three selectors |
| `FeatureX` | 53.2 | 0.3440 | Faster than combined union baseline |

### 6.3 Possible Reasons for Observed Differences
1. **Why our standalone baselines (`KNN`, `NN`, `SVM`, `DT`) are +17% to +20% more accurate than Table 11:**
   - The UCI `student-por.csv` dataset with `G1`/`G2` included has an **84.6% Pass rate** and strong linear correlation between `G2` and `G3` ($r \approx 0.92$), so a tuned Decision Tree of depth 3 already achieves ~90% accuracy. It is unusually *low* for tuned `SVM`/`NN`/`DT` on this dataset to average only 69.7–72.5% in Table 11 — possibly indicating unstated differences in the paper's target encoding (e.g., multiclass or stricter threshold such as `G3 >= 12`, which would be more balanced and explain why the paper's Specificity `0.72–0.92` is much closer to its Recall `0.64–0.90` than under `G3 >= 10`!), unstated subsampling, or omitted preprocessing.
2. **Why our Specificity is lower than Table 11 (`0.8000` vs. `0.9176` for FeatureX-CWFVC):**
   - Under `G3 >= 10`, only 30 test students are in the Fail class, so each single false positive shifts Specificity by **3.33%**. Standard accuracy/F1 optimization favors the majority Pass class (84.6%).
3. **Why our `FeatureX-CWFVC` accuracy matches Table 11 so closely (`0.9128` vs. `0.9076`):**
   - This is genuinely consistent with the strong predictive signal of `G1`/`G2` and the ensemble smoothing out NB/NN/SVM errors — however, we must emphasize that on the *single* seed-42 split, `DT-SVM` (`0.9282`) actually edged out `FeatureX-CWFVC` (`0.9128`), whereas across **10 random splits**, `FeatureX-CWFVC` clearly led (**`0.9333 ± 0.0160`**)!
4. **Why processing times differ by orders of magnitude:**
   - Modern Python/scikit-learn runs `chi2` on a `454 × 32` matrix in `0.015 s` (15 milliseconds), not `66.1 s`. The original paper's timings (e.g., `13 s` for `NB`, `199 s` for `NB-KNN`, `66.1 s` for `CHI`) cannot be reproduced on standard hardware and likely reflect either a much heavier wrapper loop, repeated CV/grid searches, or typographical errors (such as reporting `81 s` as the average of `14, 19, 28, 36, 48`).

---

## 7. Challenges and Limitations
1. **No public code or exact preprocessed dataset:** Both are *"available upon reasonable request"*, leaving several critical implementation details unrecoverable.
2. **Ambiguous binarization threshold:** Because the paper never specifies `G3 >= 10` vs. another threshold (e.g., `G3 >= 12` or 3-class/5-class), exact class balance cannot be confirmed.
3. **Small minority class in the 30% test split:** Only 30 failing students exist in the test set, making Specificity high-variance across random splits (std ≈ `0.06–0.10`).
4. **Paper-level reporting flaws:** Identical Tables 5 & 6, `TP == FP` in Table 4, duplicated `reason` in Table 9, contradictory Step 10 vs. Step 11 in Algorithm 2, and incorrect runtime average in Table 11 prevent faithful table-by-table replication.
5. **Minor scikit-learn deprecation warning:** `SVC(probability=True)` emits a `FutureWarning` in scikit-learn 1.10 (replaced by `CalibratedClassifierCV` in v1.11); kept here for backward compatibility with Google Colab and scikit-learn 1.5+.

---

## 8. Reproduction Success & Incomplete Components

| Component | Status | Notes |
|---|---|---|
| Exact Dataset Verification (`student-por.csv`, 649×33) | **Exact Match** | Official UCI source, 0 missing values, 2 schools |
| Preprocessing (`LabelEncoder`, 70:30 split) | **Reproduced** | Standard `G3 >= 10` threshold documented as assumption |
| FeatureX (Algorithm 1) & 4 Comparison Selectors | **Methodologically Reproduced** | Min-max normalization + consensus `>= 2/3` documented |
| CWFVC (Algorithm 2) + Metric-Weighted CM | **Methodologically Reproduced** | Exact weights `[0.6, 0.1, 0.1, 0.1, 0.1]`; FeatureX won auto-selection |
| All 5 Classifiers + `GridSearchCV` + 5 Ensemble Baselines | **Reproduced** | Exact parameter grids designed cleanly since paper omitted them |
| `FeatureX-CWFVC` Headline Accuracy (`0.9076` vs. `0.9128`) | **Closely Matched (+0.0052)** | Exact Table 9 subset also scored `0.9077` |
| Standalone Baseline Numbers (Table 11) | **Substantially Different** | Reproduced baselines scored +7.6% to +20.1% higher |
| Table 4 / 5 / 6 / 8 Exact Cell Values | **Not Reproducible** | Internal paper inconsistencies + timing orders-of-magnitude gap |
| Early Intervention Claim (without `G1`/`G2`) | **Caveat Identified** | Accuracy drops to ~0.805, Specificity collapses to ~0.333 |

### Visual Artifacts Generated
- [01_target_distribution.png](file:///d:/3_2/ML/Mltask/figures/01_target_distribution.png)
- [02_featurex_rankings.png](file:///d:/3_2/ML/Mltask/figures/02_featurex_rankings.png)
- [03_table10_heatmap.png](file:///d:/3_2/ML/Mltask/figures/03_table10_heatmap.png)
- [04_confusion_matrices.png](file:///d:/3_2/ML/Mltask/figures/04_confusion_matrices.png)
- [05_original_vs_reproduced.png](file:///d:/3_2/ML/Mltask/figures/05_original_vs_reproduced.png)
- [06_processing_time.png](file:///d:/3_2/ML/Mltask/figures/06_processing_time.png)
- [07_fs_sample_size_trends.png](file:///d:/3_2/ML/Mltask/figures/07_fs_sample_size_trends.png)
- [08_ablation_prior_grades.png](file:///d:/3_2/ML/Mltask/figures/08_ablation_prior_grades.png)
- [09_multiseed_stability.png](file:///d:/3_2/ML/Mltask/figures/09_multiseed_stability.png)
