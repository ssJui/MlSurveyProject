"""
Main executable experiment runner reproducing Malik & Jothimani (2024).

Usage:
    python -m src.run_experiments

Produces:
- results/*.csv and results/*.json
- figures/*.png
- logs/experiment_run.log
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from .evaluation import compute_metrics
from .feature_selection import (
    chi_fi_rfe_ft_selection,
    chi_square_selection,
    feature_importance_selection,
    featurex_selection,
    get_all_selectors,
    rfe_selection,
)
from .models import (
    CWFVCModel,
    TABLE11_ENSEMBLES,
    build_voting_ensemble,
    cross_validate_model,
    tune_classifiers,
)
from .plotting import (
    plot_ablation_and_stability,
    plot_confusion_matrices,
    plot_feature_rankings,
    plot_fs_sample_size_trends,
    plot_multiseed_stability,
    plot_original_vs_reproduced,
    plot_processing_time,
    plot_table10_heatmap,
    plot_target_distribution,
)
from .preprocessing import (
    PAPER_TABLE9_FEATURES,
    PASS_THRESHOLD,
    get_dataset_summary,
    load_raw_dataset,
    preprocess_dataset,
    split_dataset,
)

# Exact published values from Table 11 (Averages, pp. 8781-8782) of Malik & Jothimani (2024).
PAPER_TABLE11_AVG: Dict[str, Dict[str, float]] = {
    "KNN":            {"Accuracy": 0.6815, "Precision": 0.6980, "Recall": 0.6399, "Specificity": 0.7231, "F1": 0.6677, "Error_Rate": 0.3185, "Time_Seconds": 87.0},
    "NN":             {"Accuracy": 0.6967, "Precision": 0.7145, "Recall": 0.6551, "Specificity": 0.7383, "F1": 0.6835, "Error_Rate": 0.3033, "Time_Seconds": 112.0},
    "SVM":            {"Accuracy": 0.7108, "Precision": 0.7295, "Recall": 0.6701, "Specificity": 0.7515, "F1": 0.6986, "Error_Rate": 0.2892, "Time_Seconds": 57.0},
    "DT":             {"Accuracy": 0.7245, "Precision": 0.7442, "Recall": 0.6842, "Specificity": 0.7648, "F1": 0.7129, "Error_Rate": 0.2755, "Time_Seconds": 32.0},
    "NB":             {"Accuracy": 0.7392, "Precision": 0.7595, "Recall": 0.7003, "Specificity": 0.7781, "F1": 0.7287, "Error_Rate": 0.2608, "Time_Seconds": 13.0},
    "DT-SVM":         {"Accuracy": 0.8165, "Precision": 0.8366, "Recall": 0.7873, "Specificity": 0.8457, "F1": 0.8111, "Error_Rate": 0.1835, "Time_Seconds": 89.0},
    "NB-KNN":         {"Accuracy": 0.7634, "Precision": 0.7849, "Recall": 0.7263, "Specificity": 0.8005, "F1": 0.7544, "Error_Rate": 0.2366, "Time_Seconds": 199.0},
    "DT-SVM-KNN":     {"Accuracy": 0.7827, "Precision": 0.8053, "Recall": 0.7465, "Specificity": 0.8189, "F1": 0.7747, "Error_Rate": 0.2173, "Time_Seconds": 119.0},
    "NB-NN-DT":       {"Accuracy": 0.8697, "Precision": 0.8859, "Recall": 0.8497, "Specificity": 0.8897, "F1": 0.8673, "Error_Rate": 0.1303, "Time_Seconds": 45.0},
    "SVM-NB-KNN":     {"Accuracy": 0.8405, "Precision": 0.8604, "Recall": 0.8138, "Specificity": 0.8672, "F1": 0.8363, "Error_Rate": 0.1595, "Time_Seconds": 70.0},
    "FeatureX-CWFVC": {"Accuracy": 0.9076, "Precision": 0.9163, "Recall": 0.8975, "Specificity": 0.9176, "F1": 0.9068, "Error_Rate": 0.0924, "Time_Seconds": 81.0},
}

# Exact published values from Table 10 (p. 8780)
PAPER_TABLE10: List[Dict] = [
    {"FS_Technique": "CHI", "Classifier": "KNN", "Accuracy": 0.85, "Recall": 0.80, "Precision": 0.87, "F1": 0.83, "Confidence_Measure": 0.72},
    {"FS_Technique": "CHI", "Classifier": "NN",  "Accuracy": 0.88, "Recall": 0.85, "Precision": 0.90, "F1": 0.87, "Confidence_Measure": 0.78},
    {"FS_Technique": "CHI", "Classifier": "SVM", "Accuracy": 0.87, "Recall": 0.84, "Precision": 0.89, "F1": 0.86, "Confidence_Measure": 0.76},
    {"FS_Technique": "CHI", "Classifier": "DT",  "Accuracy": 0.80, "Recall": 0.78, "Precision": 0.82, "F1": 0.80, "Confidence_Measure": 0.68},
    {"FS_Technique": "CHI", "Classifier": "NB",  "Accuracy": 0.82, "Recall": 0.79, "Precision": 0.84, "F1": 0.81, "Confidence_Measure": 0.70},
    {"FS_Technique": "FI",  "Classifier": "KNN", "Accuracy": 0.86, "Recall": 0.81, "Precision": 0.88, "F1": 0.84, "Confidence_Measure": 0.74},
    {"FS_Technique": "FI",  "Classifier": "NN",  "Accuracy": 0.89, "Recall": 0.86, "Precision": 0.91, "F1": 0.88, "Confidence_Measure": 0.80},
    {"FS_Technique": "FI",  "Classifier": "SVM", "Accuracy": 0.88, "Recall": 0.85, "Precision": 0.90, "F1": 0.87, "Confidence_Measure": 0.79},
    {"FS_Technique": "FI",  "Classifier": "DT",  "Accuracy": 0.81, "Recall": 0.79, "Precision": 0.83, "F1": 0.81, "Confidence_Measure": 0.69},
    {"FS_Technique": "FI",  "Classifier": "NB",  "Accuracy": 0.83, "Recall": 0.80, "Precision": 0.85, "F1": 0.82, "Confidence_Measure": 0.71},
    {"FS_Technique": "RFE", "Classifier": "KNN", "Accuracy": 0.87, "Recall": 0.83, "Precision": 0.89, "F1": 0.86, "Confidence_Measure": 0.77},
    {"FS_Technique": "RFE", "Classifier": "NN",  "Accuracy": 0.90, "Recall": 0.87, "Precision": 0.92, "F1": 0.89, "Confidence_Measure": 0.82},
    {"FS_Technique": "RFE", "Classifier": "SVM", "Accuracy": 0.89, "Recall": 0.86, "Precision": 0.91, "F1": 0.88, "Confidence_Measure": 0.81},
    {"FS_Technique": "RFE", "Classifier": "DT",  "Accuracy": 0.82, "Recall": 0.80, "Precision": 0.84, "F1": 0.82, "Confidence_Measure": 0.71},
    {"FS_Technique": "RFE", "Classifier": "NB",  "Accuracy": 0.84, "Recall": 0.81, "Precision": 0.86, "F1": 0.83, "Confidence_Measure": 0.73},
    {"FS_Technique": "CHI_FI_RFE_FT", "Classifier": "KNN", "Accuracy": 0.86, "Recall": 0.84, "Precision": 0.88, "F1": 0.87, "Confidence_Measure": 0.79},
    {"FS_Technique": "CHI_FI_RFE_FT", "Classifier": "NN",  "Accuracy": 0.85, "Recall": 0.85, "Precision": 0.83, "F1": 0.89, "Confidence_Measure": 0.80},
    {"FS_Technique": "CHI_FI_RFE_FT", "Classifier": "SVM", "Accuracy": 0.88, "Recall": 0.85, "Precision": 0.88, "F1": 0.85, "Confidence_Measure": 0.81},
    {"FS_Technique": "CHI_FI_RFE_FT", "Classifier": "DT",  "Accuracy": 0.88, "Recall": 0.84, "Precision": 0.85, "F1": 0.83, "Confidence_Measure": 0.79},
    {"FS_Technique": "CHI_FI_RFE_FT", "Classifier": "NB",  "Accuracy": 0.90, "Recall": 0.86, "Precision": 0.90, "F1": 0.85, "Confidence_Measure": 0.80},
    {"FS_Technique": "FeatureX", "Classifier": "KNN", "Accuracy": 0.88, "Recall": 0.84, "Precision": 0.90, "F1": 0.87, "Confidence_Measure": 0.78},
    {"FS_Technique": "FeatureX", "Classifier": "NN",  "Accuracy": 0.91, "Recall": 0.88, "Precision": 0.93, "F1": 0.88, "Confidence_Measure": 0.81},
    {"FS_Technique": "FeatureX", "Classifier": "SVM", "Accuracy": 0.90, "Recall": 0.87, "Precision": 0.92, "F1": 0.89, "Confidence_Measure": 0.82},
    {"FS_Technique": "FeatureX", "Classifier": "DT",  "Accuracy": 0.83, "Recall": 0.81, "Precision": 0.85, "F1": 0.83, "Confidence_Measure": 0.72},
    {"FS_Technique": "FeatureX", "Classifier": "NB",  "Accuracy": 0.91, "Recall": 0.88, "Precision": 0.92, "F1": 0.88, "Confidence_Measure": 0.81},
    {"FS_Technique": "FeatureX-CWFVC", "Classifier": "KNN", "Accuracy": 0.89, "Recall": 0.87, "Precision": 0.90, "F1": 0.88, "Confidence_Measure": 0.80},
    {"FS_Technique": "FeatureX-CWFVC", "Classifier": "NN",  "Accuracy": 0.91, "Recall": 0.89, "Precision": 0.93, "F1": 0.89, "Confidence_Measure": 0.83},
    {"FS_Technique": "FeatureX-CWFVC", "Classifier": "SVM", "Accuracy": 0.93, "Recall": 0.89, "Precision": 0.92, "F1": 0.91, "Confidence_Measure": 0.82},
    {"FS_Technique": "FeatureX-CWFVC", "Classifier": "DT",  "Accuracy": 0.93, "Recall": 0.87, "Precision": 0.89, "F1": 0.87, "Confidence_Measure": 0.84},
    {"FS_Technique": "FeatureX-CWFVC", "Classifier": "NB",  "Accuracy": 0.91, "Recall": 0.88, "Precision": 0.92, "F1": 0.88, "Confidence_Measure": 0.81},
]

PAPER_TABLE8_TIMES: Dict[str, float] = {
    "CHI": 66.1,
    "FI": 66.7,
    "RFE": 60.6,
    "CHI_FI_RFE_FT": 55.7,
    "FeatureX": 53.2,
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("reproduction")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "student-por.csv"
    results_dir = root / "results"
    figures_dir = root / "figures"
    logs_dir = root / "logs"

    for d in (results_dir, figures_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(logs_dir / "experiment_run.log")
    t_start = time.perf_counter()

    logger.info("=== Reproduction of Malik & Jothimani (2024): FeatureX & CWFVC ===")
    logger.info("Environment: Python %s | numpy %s | pandas %s | scikit-learn %s | OS %s",
                platform.python_version(), np.__version__, pd.__version__, sklearn.__version__, platform.platform())

    # ------------------------------------------------------------------
    # 1. Load, verify, and preprocess dataset
    # ------------------------------------------------------------------
    df = load_raw_dataset(data_path)
    summary = get_dataset_summary(df, pass_threshold=PASS_THRESHOLD)
    logger.info("Loaded dataset: shape=(%d, %d), missing=%d, schools=%s",
                summary["n_rows"], summary["n_cols"], summary["missing_values"], summary["schools"])
    logger.info("Target (G3 >= %d): Pass=%d (%.1f%%), Fail=%d (%.1f%%), G3 mean=%.2f, std=%.2f",
                PASS_THRESHOLD, summary["n_pass"], 100 * summary["pass_rate"],
                summary["n_fail"], 100 * (1 - summary["pass_rate"]), summary["g3_mean"], summary["g3_std"])

    with open(results_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    X, y, encoders = preprocess_dataset(df, pass_threshold=PASS_THRESHOLD, include_prior_grades=True)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.30, random_state=42, stratify=True)
    logger.info("70:30 stratified split: train=%d (Pass=%d, Fail=%d), test=%d (Pass=%d, Fail=%d)",
                len(X_train), int((y_train == 1).sum()), int((y_train == 0).sum()),
                len(X_test), int((y_test == 1).sum()), int((y_test == 0).sum()))

    plot_target_distribution(df, PASS_THRESHOLD, figures_dir / "01_target_distribution.png")

    # ------------------------------------------------------------------
    # 2. Feature selection on X_train (reproducing Table 8 & Table 9)
    # ------------------------------------------------------------------
    logger.info("--- Step 2: Feature Selection (CHI, FI, RFE, CHI_FI_RFE_FT, FeatureX) ---")
    fs_results = {}
    fs_timing_rows = []
    fs_selected_rows = []

    for name, fn in [
        ("CHI", lambda: chi_square_selection(X_train, y_train, top_k=19)),
        ("FI", lambda: feature_importance_selection(X_train, y_train, top_k=19, random_state=42)),
        ("RFE", lambda: rfe_selection(X_train, y_train, n_features_to_select=14, random_state=42)),
        ("CHI_FI_RFE_FT", lambda: chi_fi_rfe_ft_selection(X_train, y_train, ft_threshold=0.1, rfe_n_features=14, top_k=15, random_state=42)),
        ("FeatureX", lambda: featurex_selection(X_train, y_train, ft_threshold=0.1, rfe_n_features=14, min_freq_count=2, max_features=10, random_state=42)),
    ]:
        t0 = time.perf_counter()
        res = fn()
        elapsed = time.perf_counter() - t0
        fs_results[name] = res
        fs_timing_rows.append({
            "FS_Method": name,
            "Reproduced_Time_Seconds": round(elapsed, 4),
            "Paper_Table8_Time_Seconds": PAPER_TABLE8_TIMES[name],
            "N_Selected": len(res.selected_features),
        })
        paper_ref_key = f"{name}_Table9"
        paper_feats = PAPER_TABLE9_FEATURES.get(paper_ref_key, [])
        overlap = sorted(set(res.selected_features) & set(paper_feats))
        fs_selected_rows.append({
            "FS_Method": name,
            "Reproduced_Count": len(res.selected_features),
            "Reproduced_Features": ", ".join(res.selected_features),
            "Paper_Table9_Count": len(paper_feats),
            "Paper_Table9_Features": ", ".join(paper_feats),
            "Overlap_Count": len(overlap),
            "Overlap_Features": ", ".join(overlap),
        })
        logger.info("FS %-14s | k=%2d | time=%.4fs | selected=%s | overlap_with_Table9=%d/%d (%s)",
                    name, len(res.selected_features), elapsed, res.selected_features,
                    len(overlap), len(paper_feats), overlap)

    pd.DataFrame(fs_timing_rows).to_csv(results_dir / "table8_fs_processing_time.csv", index=False)
    pd.DataFrame(fs_selected_rows).to_csv(results_dir / "table9_selected_features.csv", index=False)
    plot_feature_rankings(fs_results["FeatureX"], figures_dir / "02_featurex_rankings.png")

    # FeatureX frequency-threshold sensitivity note (FT=0.1 literal vs consensus count>=2 vs count==3)
    fx_literal_ft01 = featurex_selection(X_train, y_train, ft_threshold=0.1, rfe_n_features=14, min_freq_count=1, max_features=None, random_state=42)
    fx_consensus_2 = featurex_selection(X_train, y_train, ft_threshold=0.1, rfe_n_features=14, min_freq_count=2, max_features=10, random_state=42)
    fx_consensus_3 = featurex_selection(X_train, y_train, ft_threshold=0.1, rfe_n_features=14, min_freq_count=3, max_features=None, random_state=42)
    with open(results_dir / "featurex_ft_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump({
            "literal_freq_ge_0.1_no_cap": {"count": len(fx_literal_ft01.selected_features), "features": fx_literal_ft01.selected_features},
            "consensus_count_ge_2_cap_10": {"count": len(fx_consensus_2.selected_features), "features": fx_consensus_2.selected_features},
            "strict_intersection_count_eq_3": {"count": len(fx_consensus_3.selected_features), "features": fx_consensus_3.selected_features},
            "table9_exact": {"count": len(PAPER_TABLE9_FEATURES["FeatureX_Table9"]), "features": PAPER_TABLE9_FEATURES["FeatureX_Table9"]},
        }, f, indent=2)
    logger.info("FeatureX FT sensitivity: literal(>=1/3)=%d feats, consensus(>=2/3, cap 10)=%d feats, strict(3/3)=%d feats",
                len(fx_literal_ft01.selected_features), len(fx_consensus_2.selected_features), len(fx_consensus_3.selected_features))

    # ------------------------------------------------------------------
    # 3. Hyperparameter Tuning via GridSearchCV (Section 5.5)
    # ------------------------------------------------------------------
    logger.info("--- Step 3: GridSearchCV Hyperparameter Tuning (on full 32 training features) ---")
    best_estimators, best_params = tune_classifiers(X_train, y_train, cv_splits=5, scoring="f1", random_state=42, use_scaling=True)
    with open(results_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    for clf_name, params in best_params.items():
        logger.info("Best params %-4s: %s", clf_name, params)

    # Also tune specifically on FeatureX-selected 10 features for FeatureX-CWFVC
    fx_feats = fs_results["FeatureX"].selected_features
    fx_best_estimators, fx_best_params = tune_classifiers(X_train[fx_feats], y_train, cv_splits=5, scoring="f1", random_state=42, use_scaling=True)
    with open(results_dir / "best_hyperparameters_featurex.json", "w", encoding="utf-8") as f:
        json.dump(fx_best_params, f, indent=2)

    # ------------------------------------------------------------------
    # 4. Reproduce Table 10: FS Technique × Classifier (70:30 Test Set)
    # ------------------------------------------------------------------
    logger.info("--- Step 4: Reproducing Table 10 (FS Techniques × Classifiers) ---")
    t10_rows = []
    for fs_name, res in fs_results.items():
        feats = res.selected_features
        for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
            est = clone(best_estimators[clf_name])
            est.fit(X_train[feats], y_train)
            preds = est.predict(X_test[feats])
            m = compute_metrics(y_test, preds)
            t10_rows.append({
                "FS_Technique": fs_name,
                "Classifier": clf_name,
                "N_Features": len(feats),
                "Accuracy": m["Accuracy"],
                "Recall": m["Recall"],
                "Precision": m["Precision"],
                "Specificity": m["Specificity"],
                "F1": m["F1"],
                "Error_Rate": m["Error_Rate"],
                "Kappa": m["Kappa"],
                "Confidence_Measure": m["Confidence_Measure"],
            })

    # Also include Paper's exact Table 9 FeatureX 10-feature subset
    t9_feats = PAPER_TABLE9_FEATURES["FeatureX_Table9"]
    for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
        est = clone(best_estimators[clf_name])
        est.fit(X_train[t9_feats], y_train)
        preds = est.predict(X_test[t9_feats])
        m = compute_metrics(y_test, preds)
        t10_rows.append({
            "FS_Technique": "FeatureX_Table9",
            "Classifier": clf_name,
            "N_Features": len(t9_feats),
            "Accuracy": m["Accuracy"],
            "Recall": m["Recall"],
            "Precision": m["Precision"],
            "Specificity": m["Specificity"],
            "F1": m["F1"],
            "Error_Rate": m["Error_Rate"],
            "Kappa": m["Kappa"],
            "Confidence_Measure": m["Confidence_Measure"],
        })

    t10_df = pd.DataFrame(t10_rows)
    t10_df.to_csv(results_dir / "table10_reproduced.csv", index=False)

    # Side-by-side comparison with paper's Table 10
    paper_t10_df = pd.DataFrame(PAPER_TABLE10)
    paper_t10_df.to_csv(results_dir / "table10_original_paper.csv", index=False)
    t10_comp = paper_t10_df[paper_t10_df["FS_Technique"] != "FeatureX-CWFVC"].merge(
        t10_df, on=["FS_Technique", "Classifier"], suffixes=("_Original", "_Reproduced")
    )
    for col in ["Accuracy", "Recall", "Precision", "F1", "Confidence_Measure"]:
        t10_comp[f"{col}_Diff"] = t10_comp[f"{col}_Reproduced"] - t10_comp[f"{col}_Original"]
    t10_comp.to_csv(results_dir / "table10_comparison.csv", index=False)
    plot_table10_heatmap(t10_df, figures_dir / "03_table10_heatmap.png")

    # ------------------------------------------------------------------
    # 5. Full CWFVC Algorithm (Algorithm 2) + Variants
    # ------------------------------------------------------------------
    logger.info("--- Step 5: Running CWFVC (Algorithm 2) & Variants ---")
    cwfvc_variants = {}
    cwfvc_summary_rows = []

    variant_configs = [
        ("CWFVC_AutoFS_Top3_Soft_Eq",      dict(top_k_classifiers=3, voting="soft", weight_by_confidence=False, forced_fs_name=None, forced_features=None)),
        ("CWFVC_AutoFS_Top5_Soft_Eq",      dict(top_k_classifiers=5, voting="soft", weight_by_confidence=False, forced_fs_name=None, forced_features=None)),
        ("CWFVC_AutoFS_Top3_Hard_Eq",      dict(top_k_classifiers=3, voting="hard", weight_by_confidence=False, forced_fs_name=None, forced_features=None)),
        ("CWFVC_AutoFS_Top3_Soft_CMW",     dict(top_k_classifiers=3, voting="soft", weight_by_confidence=True,  forced_fs_name=None, forced_features=None)),
        ("FeatureX_CWFVC_Top3_Soft_Eq",    dict(top_k_classifiers=3, voting="soft", weight_by_confidence=False, forced_fs_name="FeatureX", forced_features=fx_feats)),
        ("FeatureX_CWFVC_Top5_Soft_Eq",    dict(top_k_classifiers=5, voting="soft", weight_by_confidence=False, forced_fs_name="FeatureX", forced_features=fx_feats)),
        ("FeatureX_CWFVC_Top3_Hard_Eq",    dict(top_k_classifiers=3, voting="hard", weight_by_confidence=False, forced_fs_name="FeatureX", forced_features=fx_feats)),
        ("FeatureX_CWFVC_Top3_Soft_CMW",   dict(top_k_classifiers=3, voting="soft", weight_by_confidence=True,  forced_fs_name="FeatureX", forced_features=fx_feats)),
        ("FeatureX_T9_CWFVC_Top3_Soft_Eq", dict(top_k_classifiers=3, voting="soft", weight_by_confidence=False, forced_fs_name="FeatureX_Table9", forced_features=t9_feats)),
    ]

    for vname, cfg in variant_configs:
        est_pool = fx_best_estimators if cfg["forced_fs_name"] == "FeatureX" else best_estimators
        cwfvc = CWFVCModel(base_estimators=est_pool, cv_splits=5, ft_threshold=0.1, random_state=42, **cfg)
        cwfvc.fit(X_train, y_train)
        preds = cwfvc.predict(X_test)
        m = compute_metrics(y_test, preds)
        cwfvc_variants[vname] = (cwfvc, preds, m)
        cwfvc_summary_rows.append({
            "Variant": vname,
            "Selected_FS": cwfvc.best_fs_name_,
            "N_Features": len(cwfvc.selected_features_),
            "Top_Classifiers": ", ".join(cwfvc.top_classifiers_),
            "Voting": cfg["voting"],
            "CM_Weighted": cfg["weight_by_confidence"],
            **m,
            "Fit_Time_Seconds": round(cwfvc.fit_time_, 4),
        })
        logger.info("%-32s | FS=%-15s | Top=%-18s | Acc=%.4f | Prec=%.4f | Rec=%.4f | Spec=%.4f | F1=%.4f | Err=%.4f | t=%.3fs",
                    vname, cwfvc.best_fs_name_, ",".join(cwfvc.top_classifiers_),
                    m["Accuracy"], m["Precision"], m["Recall"], m["Specificity"], m["F1"], m["Error_Rate"], cwfvc.fit_time_)

    # Save CWFVC internal CV table (from AutoFS Top-3 run)
    auto_cwfvc = cwfvc_variants["CWFVC_AutoFS_Top3_Soft_Eq"][0]
    auto_cwfvc.cv_table_.to_csv(results_dir / "cwfvc_internal_cv_table.csv", index=False)
    with open(results_dir / "cwfvc_fs_confidence_scores.json", "w", encoding="utf-8") as f:
        json.dump(auto_cwfvc.fs_confidence_, f, indent=2)
    pd.DataFrame(cwfvc_summary_rows).to_csv(results_dir / "cwfvc_variants_summary.csv", index=False)
    logger.info("CWFVC AutoFS mean CV Confidence Measures: %s -> Winner: %s",
                {k: round(v, 4) for k, v in auto_cwfvc.fs_confidence_.items()}, auto_cwfvc.best_fs_name_)

    # ------------------------------------------------------------------
    # 6. Full 70:30 Test-Set Benchmark & Comparison vs Table 11 Averages
    # ------------------------------------------------------------------
    logger.info("--- Step 6: Full Dataset (N=649, 70:30 split) Benchmark vs Paper Table 11 ---")
    t11_full_rows = []
    cm_predictions: Dict[str, np.ndarray] = {}

    # 5 standalone base classifiers (all 32 features)
    for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
        t0 = time.perf_counter()
        model = clone(best_estimators[clf_name])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        elapsed = time.perf_counter() - t0
        m = compute_metrics(y_test, preds)
        t11_full_rows.append({"Model": clf_name, **m, "Time_Seconds": elapsed})
        cm_predictions[clf_name] = preds

    # 5 ensemble baselines from Table 11 (soft voting with equal weights on all 32 features)
    for ens_name, members in TABLE11_ENSEMBLES.items():
        t0 = time.perf_counter()
        ens = build_voting_ensemble(best_estimators, members, voting="soft")
        ens.fit(X_train, y_train)
        preds = ens.predict(X_test)
        elapsed = time.perf_counter() - t0
        m = compute_metrics(y_test, preds)
        t11_full_rows.append({"Model": ens_name, **m, "Time_Seconds": elapsed})
        if ens_name in ("NB-NN-DT", "SVM-NB-KNN"):
            cm_predictions[ens_name] = preds

    # Primary FeatureX-CWFVC (Top-3 soft equal weights, matching Algorithm 2 Step 10)
    fx_cwfvc_model, fx_cwfvc_preds, fx_cwfvc_m = cwfvc_variants["FeatureX_CWFVC_Top3_Soft_Eq"]
    t11_full_rows.append({"Model": "FeatureX-CWFVC", **fx_cwfvc_m, "Time_Seconds": fx_cwfvc_model.fit_time_})
    cm_predictions["FeatureX-CWFVC"] = fx_cwfvc_preds

    t11_full_df = pd.DataFrame(t11_full_rows)
    t11_full_df.to_csv(results_dir / "table11_full_649_reproduced.csv", index=False)

    # Build direct comparison table vs Paper Table 11 Averages
    comp_rows = []
    for _, row in t11_full_df.iterrows():
        mname = row["Model"]
        orig = PAPER_TABLE11_AVG[mname]
        comp_rows.append({
            "Model": mname,
            "Original_Accuracy": orig["Accuracy"],
            "Reproduced_Accuracy": row["Accuracy"],
            "Diff_Accuracy": row["Accuracy"] - orig["Accuracy"],
            "Original_Precision": orig["Precision"],
            "Reproduced_Precision": row["Precision"],
            "Diff_Precision": row["Precision"] - orig["Precision"],
            "Original_Recall": orig["Recall"],
            "Reproduced_Recall": row["Recall"],
            "Diff_Recall": row["Recall"] - orig["Recall"],
            "Original_Specificity": orig["Specificity"],
            "Reproduced_Specificity": row["Specificity"],
            "Diff_Specificity": row["Specificity"] - orig["Specificity"],
            "Original_F1": orig["F1"],
            "Reproduced_F1": row["F1"],
            "Diff_F1": row["F1"] - orig["F1"],
            "Original_Error_Rate": orig["Error_Rate"],
            "Reproduced_Error_Rate": row["Error_Rate"],
            "Diff_Error_Rate": row["Error_Rate"] - orig["Error_Rate"],
            "Original_Time_s": orig["Time_Seconds"],
            "Reproduced_Time_s": row["Time_Seconds"],
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(results_dir / "table11_comparison_full_649.csv", index=False)

    plot_confusion_matrices(y_test.to_numpy(), cm_predictions, figures_dir / "04_confusion_matrices.png")
    plot_original_vs_reproduced(comp_df, figures_dir / "05_original_vs_reproduced.png")
    plot_processing_time(t11_full_df[["Model", "Time_Seconds"]], figures_dir / "06_processing_time.png")

    for _, r in comp_df.iterrows():
        logger.info("%-15s | Acc: %.4f vs %.4f (%+.4f) | F1: %.4f vs %.4f (%+.4f) | Spec: %.4f vs %.4f (%+.4f) | Err: %.4f vs %.4f (%+.4f)",
                    r["Model"], r["Reproduced_Accuracy"], r["Original_Accuracy"], r["Diff_Accuracy"],
                    r["Reproduced_F1"], r["Original_F1"], r["Diff_F1"],
                    r["Reproduced_Specificity"], r["Original_Specificity"], r["Diff_Specificity"],
                    r["Reproduced_Error_Rate"], r["Original_Error_Rate"], r["Diff_Error_Rate"])

    # ------------------------------------------------------------------
    # 7. Sample-Size Experiments (Tables 4-7: 100..600; Table 11: 100..500)
    # ------------------------------------------------------------------
    logger.info("--- Step 7: Varying Sample Size Experiments (Tables 4-7 & Table 11) ---")
    fs_sample_rows = []
    for n_samples in [100, 200, 300, 400, 500, 600]:
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n_samples, stratify=y, random_state=42)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.30, stratify=y_sub, random_state=42)
        sels = get_all_selectors(X_tr, y_tr, ft_threshold=0.1, random_state=42)
        for fs_name, sres in sels.items():
            # Evaluate using SVM (consistent strong base learner) on selected features
            clf = clone(best_estimators["SVM"])
            clf.fit(X_tr[sres.selected_features], y_tr)
            preds = clf.predict(X_te[sres.selected_features])
            m = compute_metrics(y_te, preds)
            fs_sample_rows.append({
                "FS_Method": fs_name,
                "Sample_Size": n_samples,
                "N_Features": len(sres.selected_features),
                "TP_Rate_Sensitivity": m["Recall"],
                "FP_Rate": m["FP"] / (m["FP"] + m["TN"]) if (m["FP"] + m["TN"]) > 0 else 0.0,
                "Specificity": m["Specificity"],
                "Accuracy": m["Accuracy"],
                "Precision": m["Precision"],
                "F1": m["F1"],
                "Error_Rate": m["Error_Rate"],
            })
    fs_sample_df = pd.DataFrame(fs_sample_rows)
    fs_sample_df.to_csv(results_dir / "tables4_to_7_fs_sample_sizes.csv", index=False)
    plot_fs_sample_size_trends(fs_sample_df, figures_dir / "07_fs_sample_size_trends.png")

    t11_pop_rows = []
    for n_pop in [100, 200, 300, 400, 500]:
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n_pop, stratify=y, random_state=42)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.30, stratify=y_sub, random_state=42)

        for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
            t0 = time.perf_counter()
            model = clone(best_estimators[clf_name])
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            elapsed = time.perf_counter() - t0
            m = compute_metrics(y_te, preds)
            t11_pop_rows.append({"Model": clf_name, "Student_Population": n_pop, **m, "Time_Seconds": elapsed})

        for ens_name, members in TABLE11_ENSEMBLES.items():
            t0 = time.perf_counter()
            ens = build_voting_ensemble(best_estimators, members, voting="soft")
            ens.fit(X_tr, y_tr)
            preds = ens.predict(X_te)
            elapsed = time.perf_counter() - t0
            m = compute_metrics(y_te, preds)
            t11_pop_rows.append({"Model": ens_name, "Student_Population": n_pop, **m, "Time_Seconds": elapsed})

        # FeatureX-CWFVC on this subsample (fit FS strictly on X_tr!)
        fx_sub = featurex_selection(X_tr, y_tr, ft_threshold=0.1, rfe_n_features=14, min_freq_count=2, max_features=10, random_state=42)
        cwfvc_sub = CWFVCModel(
            base_estimators=best_estimators, top_k_classifiers=3, voting="soft",
            weight_by_confidence=False, cv_splits=5, random_state=42,
            forced_fs_name="FeatureX", forced_features=fx_sub.selected_features,
        )
        cwfvc_sub.fit(X_tr, y_tr)
        preds = cwfvc_sub.predict(X_te)
        m = compute_metrics(y_te, preds)
        t11_pop_rows.append({"Model": "FeatureX-CWFVC", "Student_Population": n_pop, **m, "Time_Seconds": cwfvc_sub.fit_time_})

    t11_pop_df = pd.DataFrame(t11_pop_rows)
    t11_pop_df.to_csv(results_dir / "table11_population_breakdown.csv", index=False)

    t11_pop_avg = (
        t11_pop_df.groupby("Model", sort=False)[["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate", "Time_Seconds"]]
        .mean()
        .reset_index()
    )
    t11_pop_avg.to_csv(results_dir / "table11_population_averages.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Ablation: Without Prior Period Grades (G1, G2) & Unscaled Check
    # ------------------------------------------------------------------
    logger.info("--- Step 8: Ablation Study (Without G1 & G2; Unscaled vs Scaled) ---")
    X_no_g, y_no_g, _ = preprocess_dataset(df, pass_threshold=PASS_THRESHOLD, include_prior_grades=False)
    Xn_tr, Xn_te, yn_tr, yn_te = split_dataset(X_no_g, y_no_g, test_size=0.30, random_state=42, stratify=True)
    nog_est, _ = tune_classifiers(Xn_tr, yn_tr, cv_splits=5, scoring="f1", random_state=42, use_scaling=True)
    fx_nog = featurex_selection(Xn_tr, yn_tr, ft_threshold=0.1, rfe_n_features=14, min_freq_count=2, max_features=10, random_state=42)
    logger.info("FeatureX (NO G1/G2) selected: %s", fx_nog.selected_features)

    ablation_rows = []
    for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
        # With G1/G2
        m_with = t11_full_df[t11_full_df["Model"] == clf_name].iloc[0]
        ablation_rows.append({"Model": clf_name, "Feature_Setting": "With G1 & G2 (32 feats)", "Accuracy": float(m_with["Accuracy"]), "F1": float(m_with["F1"]), "Specificity": float(m_with["Specificity"])})
        # Without G1/G2
        est = clone(nog_est[clf_name])
        est.fit(Xn_tr, yn_tr)
        m_no = compute_metrics(yn_te, est.predict(Xn_te))
        ablation_rows.append({"Model": clf_name, "Feature_Setting": "Without G1 & G2 (30 feats)", "Accuracy": m_no["Accuracy"], "F1": m_no["F1"], "Specificity": m_no["Specificity"]})

    # FeatureX-CWFVC with vs without G1/G2
    ablation_rows.append({"Model": "FeatureX-CWFVC", "Feature_Setting": "With G1 & G2 (32 feats)", "Accuracy": fx_cwfvc_m["Accuracy"], "F1": fx_cwfvc_m["F1"], "Specificity": fx_cwfvc_m["Specificity"]})
    cwfvc_nog = CWFVCModel(base_estimators=nog_est, top_k_classifiers=3, voting="soft", cv_splits=5, random_state=42, forced_fs_name="FeatureX", forced_features=fx_nog.selected_features)
    cwfvc_nog.fit(Xn_tr, yn_tr)
    m_fx_nog = compute_metrics(yn_te, cwfvc_nog.predict(Xn_te))
    ablation_rows.append({"Model": "FeatureX-CWFVC", "Feature_Setting": "Without G1 & G2 (30 feats)", "Accuracy": m_fx_nog["Accuracy"], "F1": m_fx_nog["F1"], "Specificity": m_fx_nog["Specificity"]})

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "ablation_prior_grades.csv", index=False)
    plot_ablation_and_stability(ablation_df, figures_dir / "08_ablation_prior_grades.png")

    # Scaling ablation (with vs without StandardScaler for KNN, SVM, NN)
    unscaled_est, _ = tune_classifiers(X_train, y_train, cv_splits=5, scoring="f1", random_state=42, use_scaling=False)
    scaling_rows = []
    for clf_name in ["KNN", "SVM", "NN"]:
        m_sc = t11_full_df[t11_full_df["Model"] == clf_name].iloc[0]
        est_u = clone(unscaled_est[clf_name]).fit(X_train, y_train)
        m_un = compute_metrics(y_test, est_u.predict(X_test))
        scaling_rows.append({
            "Model": clf_name,
            "Scaled_Accuracy": float(m_sc["Accuracy"]),
            "Unscaled_Accuracy": m_un["Accuracy"],
            "Scaled_F1": float(m_sc["F1"]),
            "Unscaled_F1": m_un["F1"],
            "Scaled_Specificity": float(m_sc["Specificity"]),
            "Unscaled_Specificity": m_un["Specificity"],
        })
    pd.DataFrame(scaling_rows).to_csv(results_dir / "ablation_scaling.csv", index=False)

    # ------------------------------------------------------------------
    # 9. Multi-Seed Stability Check (10 Random Stratified 70:30 Splits)
    # ------------------------------------------------------------------
    logger.info("--- Step 9: Multi-Seed Stability Analysis (10 seeds) ---")
    seeds = [0, 7, 13, 21, 42, 77, 100, 123, 2024, 2025]
    seed_rows = []
    for seed in seeds:
        Xs_tr, Xs_te, ys_tr, ys_te = split_dataset(X, y, test_size=0.30, random_state=seed, stratify=True)
        for clf_name in ["KNN", "NN", "SVM", "DT", "NB"]:
            est = clone(best_estimators[clf_name]).fit(Xs_tr, ys_tr)
            m = compute_metrics(ys_te, est.predict(Xs_te))
            seed_rows.append({"Seed": seed, "Model": clf_name, **{k: m[k] for k in ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate"]}})
        # FeatureX-CWFVC (FS re-run strictly inside each seed's training split!)
        fx_s = featurex_selection(Xs_tr, ys_tr, ft_threshold=0.1, rfe_n_features=14, min_freq_count=2, max_features=10, random_state=seed)
        cwfvc_s = CWFVCModel(base_estimators=best_estimators, top_k_classifiers=3, voting="soft", cv_splits=5, random_state=seed, forced_fs_name="FeatureX", forced_features=fx_s.selected_features)
        cwfvc_s.fit(Xs_tr, ys_tr)
        m = compute_metrics(ys_te, cwfvc_s.predict(Xs_te))
        seed_rows.append({"Seed": seed, "Model": "FeatureX-CWFVC", **{k: m[k] for k in ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate"]}})

        # NB-NN-DT baseline
        ens_nnd = build_voting_ensemble(best_estimators, ["NB", "NN", "DT"], voting="soft").fit(Xs_tr, ys_tr)
        m = compute_metrics(ys_te, ens_nnd.predict(Xs_te))
        seed_rows.append({"Seed": seed, "Model": "NB-NN-DT", **{k: m[k] for k in ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate"]}})

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(results_dir / "multiseed_stability_10seeds.csv", index=False)
    seed_summary = seed_df.groupby("Model")[["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate"]].agg(["mean", "std"])
    seed_summary.columns = [f"{col}_{stat}" for col, stat in seed_summary.columns]
    seed_summary.reset_index().to_csv(results_dir / "multiseed_stability_summary.csv", index=False)
    plot_multiseed_stability(seed_df, figures_dir / "09_multiseed_stability.png")

    total_elapsed = time.perf_counter() - t_start
    logger.info("=== ALL EXPERIMENTS COMPLETED in %.2f seconds ===", total_elapsed)


if __name__ == "__main__":
    main()
