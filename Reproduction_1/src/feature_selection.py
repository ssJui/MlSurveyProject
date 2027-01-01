"""
Feature selection implementations reproducing Section 3 & Algorithm 1 (FeatureX)
of Malik & Jothimani (2024).

Included methods:
1. CHI (Chi-Square coefficient ranking)
2. FI (Feature Importance via Gini impurity reduction in Random Forest)
3. RFE (Recursive Feature Elimination using Decision Tree estimator)
4. CHI_FI_RFE_FT (Combined ranking filtered by Frequency Threshold FT)
5. FeatureX (Algorithm 1: CHI + FI + RFE + FT + Modified Intersection MI)

Important methodological note (ambiguities documented transparently):
- The paper specifies FT = 0.1 in Algorithm 1 without specifying score
  normalization. Raw chi-square scores span ~[0, 500], whereas Gini
  importances sum to 1 and RFE outputs ordinal ranks. We min-max normalize
  each method's importance scores to [0, 1] before thresholding against FT, so
  all three selectors operate on a comparable scale.
- For strict Algorithm 1 frequency filtering (Steps 14-19), a feature appears
  in {1, 2, 3} selector sets, giving normalized frequency in {1/3, 2/3, 1.0}.
  Notice that if FT = 0.1 is applied literally to normalized frequency, all
  union elements pass (1/3 >= 0.1). We therefore also provide `min_freq_count`
  (default=2, i.e., consensus of at least 2 of 3 selectors) and run an ablation
  comparing both interpretations alongside the exact top-10 feature subset
  listed in Table 9.
- Feature selection is ALWAYS fit strictly on (X_train, y_train) to prevent
  data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, chi2
from sklearn.tree import DecisionTreeClassifier


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Safely min-max normalize a 1D non-negative array into [0, 1]."""
    arr = np.asarray(values, dtype=float)
    vmin, vmax = np.nanmin(arr), np.nanmax(arr)
    if np.isclose(vmax, vmin):
        return np.zeros_like(arr)
    return (arr - vmin) / (vmax - vmin)


@dataclass
class SelectionResult:
    """Container for feature selection output, scores, and metadata."""

    method: str
    selected_features: List[str]
    feature_scores: Dict[str, float]
    details: Dict = field(default_factory=dict)


def chi_square_selection(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int | None = None,
    ft_threshold: float | None = None,
) -> SelectionResult:
    """Chi-square coefficient feature selection (Section 3.1, Eq. 1)."""
    # Ensure non-negative values for sklearn.feature_selection.chi2
    if (X.values < 0).any():
        raise ValueError("chi2 requires non-negative feature values.")
    raw_scores, p_values = chi2(X, y)
    raw_scores = np.nan_to_num(raw_scores, nan=0.0)
    norm_scores = _minmax_normalize(raw_scores)

    order = np.argsort(norm_scores)[::-1]
    cols = list(X.columns)
    ordered_cols = [cols[i] for i in order]

    if top_k is not None:
        selected = ordered_cols[:top_k]
    elif ft_threshold is not None:
        selected = [cols[i] for i in order if norm_scores[i] >= ft_threshold]
        if not selected:
            selected = ordered_cols[:1]
    else:
        selected = ordered_cols

    scores_dict = {cols[i]: float(norm_scores[i]) for i in order}
    raw_dict = {cols[i]: float(raw_scores[i]) for i in order}
    pval_dict = {cols[i]: float(p_values[i]) for i in order}
    return SelectionResult(
        method="CHI",
        selected_features=selected,
        feature_scores=scores_dict,
        details={"raw_chi2": raw_dict, "p_values": pval_dict},
    )


def feature_importance_selection(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int | None = None,
    ft_threshold: float | None = None,
    n_estimators: int = 100,
    random_state: int = 42,
) -> SelectionResult:
    """Gini impurity reduction feature importance (Section 3.2, Eq. 2)."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1
    )
    rf.fit(X, y)
    raw_scores = rf.feature_importances_
    norm_scores = _minmax_normalize(raw_scores)

    order = np.argsort(norm_scores)[::-1]
    cols = list(X.columns)
    ordered_cols = [cols[i] for i in order]

    if top_k is not None:
        selected = ordered_cols[:top_k]
    elif ft_threshold is not None:
        selected = [cols[i] for i in order if norm_scores[i] >= ft_threshold]
        if not selected:
            selected = ordered_cols[:1]
    else:
        selected = ordered_cols

    scores_dict = {cols[i]: float(norm_scores[i]) for i in order}
    raw_dict = {cols[i]: float(raw_scores[i]) for i in order}
    return SelectionResult(
        method="FI",
        selected_features=selected,
        feature_scores=scores_dict,
        details={"raw_importance": raw_dict},
    )


def rfe_selection(
    X: pd.DataFrame,
    y: pd.Series,
    n_features_to_select: int = 14,
    ft_threshold: float | None = None,
    random_state: int = 42,
) -> SelectionResult:
    """Recursive Feature Elimination using Decision Tree (Section 3.4, Eq. 3)."""
    base_estimator = DecisionTreeClassifier(random_state=random_state)
    n_select = min(n_features_to_select, X.shape[1])
    rfe = RFE(estimator=base_estimator, n_features_to_select=n_select, step=1)
    rfe.fit(X, y)

    cols = list(X.columns)
    rankings = rfe.ranking_
    # Convert ordinal ranking (1 = best) to normalized score in [0, 1] (1.0 = best)
    max_rank = float(rankings.max())
    if max_rank > 1:
        norm_scores = (max_rank - rankings) / (max_rank - 1.0)
    else:
        norm_scores = np.ones_like(rankings, dtype=float)

    # Secondary tie-breaker using a tree fit on the full set
    dt_full = DecisionTreeClassifier(random_state=random_state).fit(X, y)
    tie_scores = norm_scores + 1e-4 * _minmax_normalize(dt_full.feature_importances_)

    order = np.argsort(tie_scores)[::-1]
    ordered_cols = [cols[i] for i in order]

    if ft_threshold is not None:
        selected = [cols[i] for i in order if norm_scores[i] >= ft_threshold]
        if not selected:
            selected = [cols[i] for i in order if rfe.support_[i]]
    else:
        selected = [cols[i] for i in order if rfe.support_[i]]

    scores_dict = {cols[i]: float(norm_scores[i]) for i in order}
    rank_dict = {cols[i]: int(rankings[i]) for i in order}
    return SelectionResult(
        method="RFE",
        selected_features=selected,
        feature_scores=scores_dict,
        details={"rfe_ranking": rank_dict, "n_features_to_select": n_select},
    )


def chi_fi_rfe_ft_selection(
    X: pd.DataFrame,
    y: pd.Series,
    ft_threshold: float = 0.1,
    rfe_n_features: int = 14,
    top_k: int | None = 15,
    random_state: int = 42,
) -> SelectionResult:
    """
    Hybrid baseline 'CHI, FI and RFE with FT' (Tables 4-9).

    Combines normalized scores from CHI, FI, and RFE and filters by FT
    (without the Modified Intersection frequency-consensus refinement).
    """
    chi_res = chi_square_selection(X, y, ft_threshold=ft_threshold)
    fi_res = feature_importance_selection(X, y, ft_threshold=ft_threshold, random_state=random_state)
    rfe_res = rfe_selection(X, y, n_features_to_select=rfe_n_features, ft_threshold=None, random_state=random_state)

    cols = list(X.columns)
    combined_scores = {
        c: (chi_res.feature_scores[c] + fi_res.feature_scores[c] + rfe_res.feature_scores[c]) / 3.0
        for c in cols
    }
    ordered = sorted(cols, key=lambda c: combined_scores[c], reverse=True)

    # Union of features meeting FT threshold in individual selectors
    union_set = set(chi_res.selected_features) | set(fi_res.selected_features) | set(rfe_res.selected_features)
    ordered_union = [c for c in ordered if c in union_set]

    selected = ordered_union[:top_k] if top_k is not None else ordered_union
    scores_ordered = {c: float(combined_scores[c]) for c in ordered}
    return SelectionResult(
        method="CHI_FI_RFE_FT",
        selected_features=selected,
        feature_scores=scores_ordered,
        details={
            "ft_threshold": ft_threshold,
            "chi_count": len(chi_res.selected_features),
            "fi_count": len(fi_res.selected_features),
            "rfe_count": len(rfe_res.selected_features),
            "union_count": len(union_set),
        },
    )


def featurex_selection(
    X: pd.DataFrame,
    y: pd.Series,
    ft_threshold: float = 0.1,
    rfe_n_features: int = 14,
    min_freq_count: int = 2,
    max_features: int | None = 10,
    random_state: int = 42,
) -> SelectionResult:
    """
    Algorithm 1: FeatureX (Hybrid Weight-Based FS with RFE, FT, and MI).

    Steps faithfully following Algorithm 1 (p. 8763):
      1. Initialize empty set I.
      2-5. Compute CHI scores (normalized), select a_top >= FT, I <- I ∪ a_top.
      6-9. Compute FI scores (normalized), select a_1 >= FT, I <- I ∪ a_1.
     10-13. Compute RFE rankings (normalized), select a_2 >= FT, I <- I ∪ a_2.
     14. Merge a_top, a_1, a_2 into multiset F.
     15-16. Compute frequency of each feature in F, sort descending.
     17-18. Filter features meeting the frequency threshold.
     19. Update I with Modified Intersection: I <- I ∩ F.
     20. Return I (optionally capped at max_features=10 to match Table 9 / abstract).
    """
    chi_res = chi_square_selection(X, y, ft_threshold=ft_threshold)
    fi_res = feature_importance_selection(X, y, ft_threshold=ft_threshold, random_state=random_state)
    # Use RFE top-k = 14 (Table 9) OR threshold >= FT; Algorithm 1 Step 12 says >= FT.
    rfe_res = rfe_selection(X, y, n_features_to_select=rfe_n_features, ft_threshold=None, random_state=random_state)

    a_top = set(chi_res.selected_features)
    a_1 = set(fi_res.selected_features)
    a_2 = set(rfe_res.selected_features)

    # Step 1-13: Build union set I
    I_set = a_top | a_1 | a_2

    # Step 14-16: Compute occurrence frequency across the three selector sets
    cols = list(X.columns)
    freq_counts: Dict[str, int] = {}
    combined_scores: Dict[str, float] = {}
    for c in cols:
        cnt = int(c in a_top) + int(c in a_1) + int(c in a_2)
        if cnt > 0:
            freq_counts[c] = cnt
        combined_scores[c] = (
            chi_res.feature_scores[c] + fi_res.feature_scores[c] + rfe_res.feature_scores[c]
        ) / 3.0

    # Sort descending by (frequency count, average normalized score)
    ranked_in_F = sorted(
        freq_counts.keys(),
        key=lambda c: (freq_counts[c], combined_scores[c]),
        reverse=True,
    )

    # Step 17-18: Filter by frequency threshold
    F_filtered = {c for c in ranked_in_F if freq_counts[c] >= min_freq_count}

    # Step 19: Modified Intersection I <- I ∩ F
    I_final_set = I_set & F_filtered
    if not I_final_set:
        I_final_set = set(ranked_in_F[: (max_features or 10)])

    I_ordered = [c for c in ranked_in_F if c in I_final_set]

    if max_features is not None and len(I_ordered) > max_features:
        selected = I_ordered[:max_features]
    else:
        selected = I_ordered

    scores_ordered = {
        c: float(combined_scores[c])
        for c in sorted(cols, key=lambda col: combined_scores[col], reverse=True)
    }

    return SelectionResult(
        method="FeatureX",
        selected_features=selected,
        feature_scores=scores_ordered,
        details={
            "ft_threshold": ft_threshold,
            "min_freq_count": min_freq_count,
            "max_features": max_features,
            "a_top_chi": sorted(a_top),
            "a_1_fi": sorted(a_1),
            "a_2_rfe": sorted(a_2),
            "freq_counts": {c: freq_counts[c] for c in ranked_in_F},
            "intersection_size_before_cap": len(I_ordered),
        },
    )


def get_all_selectors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    ft_threshold: float = 0.1,
    random_state: int = 42,
) -> Dict[str, SelectionResult]:
    """Run all five feature selection methods reported in Tables 4-9."""
    return {
        "CHI": chi_square_selection(X_train, y_train, top_k=19),
        "FI": feature_importance_selection(X_train, y_train, top_k=19, random_state=random_state),
        "RFE": rfe_selection(X_train, y_train, n_features_to_select=14, random_state=random_state),
        "CHI_FI_RFE_FT": chi_fi_rfe_ft_selection(
            X_train, y_train, ft_threshold=ft_threshold, rfe_n_features=14, top_k=15, random_state=random_state
        ),
        "FeatureX": featurex_selection(
            X_train,
            y_train,
            ft_threshold=ft_threshold,
            rfe_n_features=14,
            min_freq_count=2,
            max_features=10,
            random_state=random_state,
        ),
    }
