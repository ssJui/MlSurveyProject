"""
Classifiers, GridSearchCV tuning, ensemble baselines, and Algorithm 2 (CWFVC)
reproducing Sections 4.2, 5.3, 5.4, and 5.5 of Malik & Jothimani (2024).

Important methodological note (missing details in the paper):
- Section 5.5 states GridSearchCV was used, but does not report the exact
  parameter grids or winning hyperparameters. We define clean, standard,
  compact scikit-learn parameter grids appropriate for a 649-row tabular dataset.
- Algorithm 2 Step 10 says "top three best performing classifiers", while
  Step 11 says `VotingClassifier(best_classifiers[:5])` with equal weights.
  We implement both Top-3 and Top-5 variants (and soft/hard voting, plus a
  confidence-weighted soft-voting variant) for full transparency.
- StandardScaler is placed inside Pipelines for distance/gradient-sensitive
  models (SVM, NN, KNN) to prevent feature-scale dominance without leaking
  test-set statistics.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .evaluation import compute_confidence_measure, compute_metrics
from .feature_selection import (
    SelectionResult,
    chi_square_selection,
    feature_importance_selection,
    featurex_selection,
    rfe_selection,
)

CWFVC_WEIGHTS = (0.6, 0.1, 0.1, 0.1, 0.1)


def get_base_models_and_grids(random_state: int = 42, use_scaling: bool = True):
    """Return the 5 base classifiers from Section 5.3 with GridSearchCV grids."""
    if use_scaling:
        svm_est = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, random_state=random_state)),
        ])
        svm_grid = {
            "clf__C": [0.5, 1.0, 5.0, 10.0],
            "clf__kernel": ["rbf", "linear"],
            "clf__gamma": ["scale", "auto"],
        }
        nn_est = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(max_iter=1000, early_stopping=False, random_state=random_state)),
        ])
        nn_grid = {
            "clf__hidden_layer_sizes": [(32,), (64,), (32, 16)],
            "clf__alpha": [0.001, 0.01, 0.1],
            "clf__learning_rate_init": [0.001, 0.01],
        }
        knn_est = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ])
        knn_grid = {
            "clf__n_neighbors": [3, 5, 7, 9, 11],
            "clf__weights": ["uniform", "distance"],
        }
    else:
        svm_est = SVC(probability=True, random_state=random_state)
        svm_grid = {
            "C": [0.5, 1.0, 5.0, 10.0],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        }
        nn_est = MLPClassifier(max_iter=1000, random_state=random_state)
        nn_grid = {
            "hidden_layer_sizes": [(32,), (64,), (32, 16)],
            "alpha": [0.001, 0.01, 0.1],
            "learning_rate_init": [0.001, 0.01],
        }
        knn_est = KNeighborsClassifier()
        knn_grid = {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
        }

    models = {
        "KNN": (knn_est, knn_grid),
        "NN": (nn_est, nn_grid),
        "SVM": (svm_est, svm_grid),
        "DT": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [3, 5, 7, None],
                "min_samples_split": [2, 5, 10],
            },
        ),
        "NB": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
        ),
    }
    return models


def tune_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    scoring: str = "f1",
    random_state: int = 42,
    use_scaling: bool = True,
) -> Tuple[Dict[str, object], Dict[str, Dict]]:
    """Run GridSearchCV on all 5 base classifiers using StratifiedKFold."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    models_and_grids = get_base_models_and_grids(random_state=random_state, use_scaling=use_scaling)

    best_estimators: Dict[str, object] = {}
    best_params: Dict[str, Dict] = {}

    for name, (est, grid) in models_and_grids.items():
        gs = GridSearchCV(
            estimator=est,
            param_grid=grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        best_estimators[name] = gs.best_estimator_
        best_params[name] = {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for k, v in gs.best_params_.items()}

    return best_estimators, best_params


def cross_validate_model(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
    weights: Tuple[float, ...] = CWFVC_WEIGHTS,
) -> Dict[str, float]:
    """Perform Stratified K-Fold CV returning mean metrics + Confidence Measure."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    fold_metrics = []
    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
        model = clone(estimator)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        fold_metrics.append(compute_metrics(y_va, preds, weights=weights))

    agg: Dict[str, float] = {}
    for key in ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Error_Rate", "Kappa"]:
        agg[key] = float(np.mean([m[key] for m in fold_metrics]))
        agg[f"{key}_std"] = float(np.std([m[key] for m in fold_metrics]))

    agg["Confidence_Measure"] = compute_confidence_measure(
        precision=agg["Precision"],
        recall=agg["Recall"],
        accuracy=agg["Accuracy"],
        f1=agg["F1"],
        kappa=agg["Kappa"],
        weights=weights,
    )
    return agg


def build_voting_ensemble(
    estimators_dict: Dict[str, object],
    names: List[str],
    voting: str = "soft",
    weights: List[float] | None = None,
) -> VotingClassifier:
    """Create a scikit-learn VotingClassifier over the requested base models."""
    est_list = [(n, clone(estimators_dict[n])) for n in names]
    return VotingClassifier(estimators=est_list, voting=voting, weights=weights)


class CWFVCModel:
    """
    Algorithm 2: Confidence-Weighted Fusion Voting Classifier (CWFVC).

    Faithfully follows Steps 3-12 of Algorithm 2 (p. 8764):
      - Applies 4 FS algorithms (CHI, FI, RFE, FeatureX) strictly on training data
      - Runs K-fold CV for all 5 classifiers on each feature subset
      - Calculates modified Confidence Measure using Weights=[0.6, 0.1, 0.1, 0.1, 0.1]
      - Selects best FS technique (argmax CM)
      - Selects top-K classifiers (default top_k=3 per Step 10; top_k=5 also supported per Step 11)
      - Builds a VotingClassifier (equal weights per Step 11, or CM-weighted optional)
    """

    def __init__(
        self,
        base_estimators: Dict[str, object],
        top_k_classifiers: int = 3,
        voting: str = "soft",
        weight_by_confidence: bool = False,
        cv_splits: int = 5,
        ft_threshold: float = 0.1,
        metric_weights: Tuple[float, ...] = CWFVC_WEIGHTS,
        random_state: int = 42,
        forced_fs_name: str | None = None,
        forced_features: List[str] | None = None,
    ):
        self.base_estimators = base_estimators
        self.top_k_classifiers = top_k_classifiers
        self.voting = voting
        self.weight_by_confidence = weight_by_confidence
        self.cv_splits = cv_splits
        self.ft_threshold = ft_threshold
        self.metric_weights = metric_weights
        self.random_state = random_state
        self.forced_fs_name = forced_fs_name
        self.forced_features = forced_features

        self.fs_results_: Dict[str, SelectionResult] = {}
        self.cv_table_: pd.DataFrame | None = None
        self.fs_confidence_: Dict[str, float] = {}
        self.best_fs_name_: str | None = None
        self.selected_features_: List[str] = []
        self.top_classifiers_: List[str] = []
        self.classifier_weights_: List[float] | None = None
        self.voting_classifier_: VotingClassifier | None = None
        self.fit_time_: float = 0.0

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "CWFVCModel":
        t0 = time.perf_counter()

        if self.forced_features is not None:
            self.best_fs_name_ = self.forced_fs_name or "Forced"
            self.selected_features_ = list(self.forced_features)
            fs_map = {self.best_fs_name_: self.selected_features_}
        else:
            # Step 3: Apply the 4 FS algorithms strictly on training data
            chi_res = chi_square_selection(X_train, y_train, top_k=19)
            fi_res = feature_importance_selection(X_train, y_train, top_k=19, random_state=self.random_state)
            rfe_res = rfe_selection(X_train, y_train, n_features_to_select=14, random_state=self.random_state)
            fx_res = featurex_selection(
                X_train, y_train, ft_threshold=self.ft_threshold, rfe_n_features=14,
                min_freq_count=2, max_features=10, random_state=self.random_state
            )
            self.fs_results_ = {
                "CHI": chi_res,
                "FI": fi_res,
                "RFE": rfe_res,
                "FeatureX": fx_res,
            }
            fs_map = {k: v.selected_features for k, v in self.fs_results_.items()}

        # Step 5-7: K-fold CV & modified Confidence Measure for each (FS, Classifier)
        rows = []
        for fs_name, feats in fs_map.items():
            X_sub = X_train[feats]
            for clf_name, clf in self.base_estimators.items():
                cv_res = cross_validate_model(
                    clf, X_sub, y_train,
                    cv_splits=self.cv_splits,
                    random_state=self.random_state,
                    weights=self.metric_weights,
                )
                rows.append({
                    "FS_Method": fs_name,
                    "Classifier": clf_name,
                    "N_Features": len(feats),
                    **cv_res,
                })

        self.cv_table_ = pd.DataFrame(rows)

        # Aggregate CM per FS method (Step 7 -> Step 8)
        fs_cm = self.cv_table_.groupby("FS_Method")["Confidence_Measure"].mean().to_dict()
        self.fs_confidence_ = {k: float(v) for k, v in fs_cm.items()}
        if self.forced_fs_name is not None and self.forced_fs_name in fs_map:
            self.best_fs_name_ = self.forced_fs_name
        else:
            self.best_fs_name_ = max(self.fs_confidence_, key=self.fs_confidence_.get)  # type: ignore[arg-type]

        self.selected_features_ = fs_map[self.best_fs_name_]

        # Step 10: Rank classifiers on the best FS subset by Confidence Measure
        best_rows = (
            self.cv_table_[self.cv_table_["FS_Method"] == self.best_fs_name_]
            .sort_values("Confidence_Measure", ascending=False)
        )
        chosen = best_rows.head(self.top_k_classifiers)
        self.top_classifiers_ = chosen["Classifier"].tolist()

        if self.weight_by_confidence:
            raw_w = chosen["Confidence_Measure"].to_numpy(dtype=float)
            self.classifier_weights_ = (raw_w / np.sum(raw_w)).tolist()
        else:
            self.classifier_weights_ = None  # Equal weights (Algorithm 2 Step 11)

        # Step 11: Build and fit VotingClassifier
        self.voting_classifier_ = build_voting_ensemble(
            self.base_estimators,
            self.top_classifiers_,
            voting=self.voting,
            weights=self.classifier_weights_,
        )
        self.voting_classifier_.fit(X_train[self.selected_features_], y_train)
        self.fit_time_ = time.perf_counter() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.voting_classifier_ is None:
            raise RuntimeError("CWFVCModel must be fitted before predict().")
        return self.voting_classifier_.predict(X[self.selected_features_])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.voting_classifier_ is None:
            raise RuntimeError("CWFVCModel must be fitted before predict_proba().")
        return self.voting_classifier_.predict_proba(X[self.selected_features_])


# Ensemble baseline combinations reported in Table 11 (p. 8781-8782)
TABLE11_ENSEMBLES: Dict[str, List[str]] = {
    "DT-SVM": ["DT", "SVM"],
    "NB-KNN": ["NB", "KNN"],
    "DT-SVM-KNN": ["DT", "SVM", "KNN"],
    "NB-NN-DT": ["NB", "NN", "DT"],
    "SVM-NB-KNN": ["SVM", "NB", "KNN"],
}
