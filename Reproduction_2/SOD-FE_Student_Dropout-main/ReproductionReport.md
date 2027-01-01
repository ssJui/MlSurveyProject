# Reproduction Report 1: SOD-FE for Student Dropout Prediction

**Original Paper:** *SOD-FE: A Supervised Outlier Detection and Feature Engineering Approach for Student Dropout Prediction*

**Authors:** Eissa Alzabidi, Önder Yakut, Sabah Saad, and Oğuz Fındık

**Journal:** Scientific Reports, 2026

**DOI:** https://doi.org/10.1038/s41598-026-56591-6

**Reproduction Scope:** Portugal Dataset

**Reproduction Approach:** Execution of the original authors' publicly available implementation and comparison of the reproduced results with the original paper.

---

## 1. Introduction

Student dropout is an important challenge in higher education. Students who discontinue their studies can face academic and economic difficulties, while educational institutions experience lower graduation rates and increased operational challenges.

Machine learning techniques can help educational institutions identify students who are at risk of dropping out. However, student datasets may contain noisy observations, irrelevant features, and imbalanced class distributions. These issues can negatively affect predictive performance.

The original research paper proposes a machine learning framework called **SOD-FE (Supervised Outlier Detection and Feature Engineering)** to improve student dropout prediction.

The main idea is to combine supervised outlier detection, feature engineering, feature selection, and machine learning classification to improve prediction performance.

In this reproduction study, the original research paper and its publicly available implementation were used. The Portugal dataset experiments were executed, and the resulting feature-selection and ablation-study results were compared with those reported in the original paper.

## 2. Objectives of the Reproduction

The main objectives of this reproduction are:

1. To understand the SOD-FE framework proposed in the original research.
2. To execute the original implementation using the Portugal dataset.
3. To reproduce the feature-selection experiment using different machine learning models.
4. To reproduce the component-wise ablation study.
5. To compare the reproduced results with the corresponding results in the original paper.
6. To identify similarities and differences between the original and reproduced results.

## 3. Overview of the Original SOD-FE Approach

SOD-FE combines supervised outlier detection and feature engineering to improve student dropout prediction.

The framework consists of several important components.

### 3.1 Supervised Outlier Detection (SOD)

The SOD method identifies potentially noisy or anomalous student records using information from the target variable.

It combines:

- Pearson correlation to measure linear relationships between features and the target.
- Mutual information to identify relevant relationships, including nonlinear dependencies.
- Interquartile Range (IQR) to identify potential outliers.
- A parameter optimization procedure to select an appropriate filtering configuration.

The IQR method calculates the lower and upper boundaries of a feature:

- Lower boundary = Q1 − 1.5 × IQR
- Upper boundary = Q3 + 1.5 × IQR
- IQR = Q3 − Q1

The SOD procedure uses class-related information to determine which observations should be considered outliers. Its parameters are optimized using F1-score.

### 3.2 Feature Engineering and Feature Selection

The original study uses feature-selection techniques to identify informative features and reduce unnecessary information.

Two important techniques are:

**Random Forest Importance (RFI):** Uses feature importance scores from a Random Forest model to identify relevant features.

**Recursive Feature Elimination (RFE):** Repeatedly removes less important features to identify a useful feature subset.

The study compares model performance using all available features, RFI-selected features, and RFE-selected features.

### 3.3 Handling Class Imbalance

The original study also investigates two oversampling techniques:

- **SMOTE:** Generates synthetic minority-class samples using existing minority-class observations.
- **ADASYN:** Generates synthetic samples with greater emphasis on minority-class observations that are more difficult to learn.

These techniques are evaluated individually and in combination with SOD and feature engineering.

### 3.4 Machine Learning Models

The original paper evaluates five classification algorithms:

1. Logistic Regression (LR)
2. Support Vector Machine (SVM)
3. Random Forest (RF)
4. Extreme Gradient Boosting (XGB)
5. Multilayer Perceptron (MLP)

Random Forest is particularly important in the ablation study.

## 4. Dataset Description

### 4.1 Portugal Dataset

The original paper uses a Portugal higher-education dataset collected through the SATDAP program.

The dataset contains:

| Attribute | Description |
|---|---|
| Total student records | 4,424 |
| Original features | 34 |
| Target variable | Student status |
| Original target classes | Enrolled, Dropout, Graduate |
| Final classification | Dropout vs. Non-dropout |
| Dropout proportion | Approximately 39% |
| Non-dropout proportion | Approximately 61% |

The dataset includes demographic, socioeconomic, and academic information about students enrolled in different undergraduate programs.

For binary dropout prediction, the original study excludes the Enrolled class and treats Graduate as the non-dropout class.

**Reproduction scope:** Only the Portugal dataset results are included in this report. The Slovakia experiment is not included.

## 5. Experimental Setup

### 5.1 Implementation

The reproduction was conducted using the original authors' publicly available SOD-FE implementation.

The original notebook was executed to generate the experimental results. The resulting outputs were collected for comparison with the original research paper.

### 5.2 Experimental Components

Two main experiments were considered:

**Experiment 1: Feature Selection Analysis**

This experiment compares five classification models using three feature configurations:

- Without feature selection
- Random Forest Importance (RFI)
- Recursive Feature Elimination (RFE)

**Experiment 2: Ablation Study**

This experiment evaluates the contribution of different components using Random Forest.

The configurations include:

- Baseline
- SMOTE
- ADASYN
- SOD
- SMOTE + SOD
- ADASYN + SOD
- SOD + FE
- ADASYN + SOD + FE
- SMOTE + SOD + FE

### 5.3 Evaluation Metrics

The experiments use the following evaluation metrics:

**Accuracy:** Measures the proportion of correctly classified observations.

**Precision:** Measures the proportion of predicted positive cases that are actually positive.

**Recall:** Measures the proportion of actual positive cases correctly identified.

**F1-score:** Represents the harmonic mean of precision and recall.

F1-score = 2 × (Precision × Recall) / (Precision + Recall)

**AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds.

Higher values generally indicate better classification performance.

The original paper reports the ablation study using five-fold cross-validation. Therefore, the cross-validation results from the reproduced notebook are used for the direct comparison below.

## 6. Reproduction Results: Feature Selection Analysis

The feature-selection experiment compares the performance of LR, SVM, RF, XGB, and MLP using three feature configurations.

### 6.1 Reproduced Results and Original Paper Results

The following table presents the reproduced Portugal results. The corresponding values match the original paper's Table 6.

| Model | Feature Selection | Accuracy (%) | F1-score (%) | AUC (%) |
|---|---|---:|---:|---:|
| LR | Without selection | 96.62 | 96.61 | 99.50 |
| LR | RFI | 96.69 | 96.68 | 99.51 |
| LR | RFE | 96.50 | 96.50 | 99.49 |
| SVM | Without selection | 96.90 | 96.89 | 99.50 |
| SVM | RFI | 96.80 | 96.80 | 99.51 |
| SVM | RFE | 96.87 | 96.87 | 99.49 |
| RF | Without selection | 97.78 | 97.78 | 99.50 |
| RF | RFI | 98.09 | 98.09 | 99.58 |
| RF | RFE | 98.02 | 98.02 | 99.57 |
| XGB | Without selection | 97.71 | 97.71 | 99.66 |
| XGB | RFI | 97.83 | 97.83 | 99.57 |
| XGB | RFE | 97.83 | 97.83 | 99.62 |
| MLP | Without selection | 96.64 | 96.64 | 99.51 |
| MLP | RFI | 96.99 | 96.99 | 99.57 |
| MLP | RFE | 96.71 | 96.71 | 99.45 |

### 6.2 Analysis of Feature Selection Results

Several observations can be made from the reproduced results.

**1. Random Forest with RFI achieved the best F1-score among the Random Forest configurations.**

- Without feature selection: 97.78%
- With RFI: 98.09%
- With RFE: 98.02%

**2. RFI improved Random Forest performance.**

The F1-score increased from 97.78% to 98.09%, representing an improvement of 0.31 percentage points.

**3. XGBoost achieved the highest AUC.**

XGBoost without feature selection achieved an AUC of 99.66%, which is the highest AUC in the feature-selection table.

**4. MLP also benefited from RFI.**

Its F1-score increased from 96.64% to 96.99%.

**5. LR and SVM showed relatively stable performance.**

Their results changed only slightly across the three feature configurations.

### 6.3 Comparison with the Original Paper

The reproduced feature-selection table matches the original paper's Table 6 for all five models and all three feature configurations.

The Random Forest with RFI configuration achieved:

- Accuracy: 98.09%
- F1-score: 98.09%
- AUC: 99.58%

These values match the corresponding results reported in the original research paper.

**Finding:** The feature-selection experiment successfully reproduced the reported Portugal results.

## 7. Reproduction Results: Ablation Study

The ablation study investigates the contribution of different components of the SOD-FE framework.

Random Forest is used as the classification model.

The reproduced notebook generated results for nine configurations. Each configuration produced a cross-validation result and a separate model-evaluation result. For comparison with the original paper's Table 7, the cross-validation results are presented here.

### 7.1 Reproduced Ablation Results

| Configuration | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | AUC (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 90.74 | 90.91 | 90.74 | 90.63 | 95.22 |
| SMOTE | 90.74 | 90.91 | 90.74 | 90.63 | 95.22 |
| ADASYN | 90.74 | 90.91 | 90.74 | 90.63 | 95.22 |
| SOD | 97.99 | 98.01 | 97.99 | 97.98 | 99.21 |
| SMOTE + SOD | 97.78 | 97.81 | 97.78 | 97.78 | 99.50 |
| ADASYN + SOD | 97.54 | 97.56 | 97.54 | 97.54 | 99.51 |
| SOD + FE | 98.07 | 98.09 | 98.07 | 98.07 | 99.26 |
| ADASYN + SOD + FE | 97.72 | 97.74 | 97.72 | 97.72 | 99.48 |
| SMOTE + SOD + FE | 98.11 | 98.13 | 98.11 | 98.11 | 99.56 |

### 7.2 Comparison with the Original Paper

The following table compares the original paper's Table 7 with the reproduced cross-validation results.

| Configuration | Original F1 (%) | Reproduced F1 (%) | Difference |
|---|---:|---:|---:|
| Baseline | 90.63 | 90.63 | 0.00 |
| SMOTE | 90.63 | 90.63 | 0.00 |
| ADASYN | 90.63 | 90.63 | 0.00 |
| SOD | 97.98 | 97.98 | 0.00 |
| SMOTE + SOD | 97.78 | 97.78 | 0.00 |
| ADASYN + SOD | 97.54 | 97.54 | 0.00 |
| SOD + FE | 98.07 | 98.07 | 0.00 |
| ADASYN + SOD + FE | 97.72 | 97.72 | 0.00 |
| SMOTE + SOD + FE | 98.09 | 98.11 | +0.02 |

*Difference = Reproduced F1-score − Original F1-score, in percentage points.*

### 7.3 Analysis of Ablation Results

**1. SOD substantially improves the baseline performance.**

The baseline F1-score is 90.63%, whereas applying SOD increases it to 97.98%.

**2. SOD + FE performs strongly.**

The combination achieves an F1-score of 98.07%, showing the effectiveness of combining outlier detection with feature engineering.

**3. Combining oversampling with SOD does not always improve the F1-score.**

SMOTE + SOD achieves 97.78%, while ADASYN + SOD achieves 97.54%. Both are lower than the SOD-only result of 97.98%.

**4. SMOTE + SOD + FE achieves the highest reproduced F1-score.**

This configuration achieves:

- Accuracy: 98.11%
- Precision: 98.13%
- Recall: 98.11%
- F1-score: 98.11%
- AUC: 99.56%

**5. The reproduced results are very close to the original paper.**

Eight configurations match the original paper's reported values across all five metrics. The final configuration has small differences in all five metrics.

### 7.4 Discussion of the Small Difference

For SMOTE + SOD + FE, the reproduced F1-score is 98.11%, whereas the original paper reports 98.09%.

The difference is only 0.02 percentage points.

Other differences in the same configuration are:

- Accuracy: +0.02 percentage points
- Precision: +0.03 percentage points
- Recall: +0.02 percentage points
- AUC: −0.02 percentage points

These are small numerical differences. Possible causes include randomization, data splitting, library versions, or implementation details. However, the exact cause cannot be established without checking the complete execution settings and random seeds.

Overall, the reproduced ablation results are highly consistent with the original paper.

## 8. Overall Discussion

The reproduction experiments provide evidence that the original SOD-FE implementation can produce results very close to those reported in the original research paper using the Portugal dataset.

The feature-selection experiment reproduced the reported Table 6 values. In particular, Random Forest with RFI achieved an F1-score of 98.09%, exactly matching the original paper.

The ablation experiment also showed strong agreement with Table 7. Eight configurations matched the reported values across accuracy, precision, recall, F1-score, and AUC. The remaining configuration showed only minor numerical differences.

The experiments also demonstrate the importance of supervised outlier detection. The baseline F1-score of 90.63% increased to 97.98% when SOD was applied.

The combination of SMOTE, SOD, and feature engineering produced the highest reproduced F1-score of 98.11%.

These findings support the effectiveness of the SOD-FE approach for the Portugal dataset.

## 9. Limitations of the Reproduction

Although the reproduced results are encouraging, some limitations should be acknowledged.

1. **Only one dataset was reproduced.** The experiments in this report cover the Portugal dataset. The Slovakia dataset was not included in this reproduction.

2. **Small numerical differences remain.** The final SMOTE + SOD + FE configuration differs slightly from the original paper.

3. **Experimental settings require further verification.** Random seeds, software versions, preprocessing order, and all model parameters should be checked to establish whether every experimental condition is identical.

4. **Generalizability was not independently evaluated.** Reproducing results on Portugal does not establish that the approach will perform equally well on other institutions or student populations.

5. **The reproduction relies on the original implementation.** The purpose was to rerun and evaluate the authors' implementation, not to independently redesign the SOD-FE framework.

## 10. Conclusion

This study reproduced important experiments from the original SOD-FE research paper using the Portugal student dataset.

Two experiments were conducted: feature-selection analysis and component-wise ablation study.

The feature-selection experiment successfully reproduced the values reported in the original paper's Table 6. Random Forest with Random Forest Importance achieved an F1-score of 98.09%, matching the original result.

The ablation study also produced results highly consistent with the original paper's Table 7. Eight of the nine configurations matched the reported values across all five evaluation metrics. The final SMOTE + SOD + FE configuration achieved an F1-score of 98.11%, compared with 98.09% in the original paper.

Therefore, the Portugal experiments provide strong evidence of successful reproduction of the reported feature-selection and ablation results, with a small numerical difference in the final ablation configuration.

Further work would be required to reproduce the Slovakia experiments and verify all implementation settings before claiming a complete reproduction of the entire original study.

## 11. References

[1] E. Alzabidi, Ö. Yakut, S. Saad, and O. Fındık, “SOD-FE: A supervised outlier detection and feature engineering approach for student dropout prediction,” *Scientific Reports*, vol. 16, 2026. https://doi.org/10.1038/s41598-026-56591-6

[2] Original SOD-FE implementation and notebook, publicly available source repository by AlzabidiEissa. The implementation was used as the basis for the reproduction experiments.

