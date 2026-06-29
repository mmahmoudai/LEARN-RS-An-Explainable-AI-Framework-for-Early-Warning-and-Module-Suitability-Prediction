"""Interpretability layer: feature importances, decision rules and the raw-unit
display tree (Table 8, Figures 5-6, Section 5.6/5.9).

The deployed model is standardised internally, but the tree is scale-invariant,
so a depth-limited *display* tree is refit on the raw (unscaled) features to
recover thresholds in their natural units (days, score points), as shown in
Figure 6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from . import config
from .features import build_features, split_X_y
from .models import make_model


def _pretty(name: str) -> str:
    if name in config.PRETTY_NAMES:
        return config.PRETTY_NAMES[name]
    if name.startswith("code_module_"):
        return f"Module {name.split('_')[-1]}"
    if name.startswith("highest_education_"):
        return f"Highest education: {name.split('_', 2)[-1]}"
    return name.replace("_", " ")


def fit_full_tree(X, y):
    """Fit the tuned LEARN-RS tree (gini/8/50) on all rows; return the pipeline."""
    pipe = make_model("Decision Tree (LEARN-RS)", list(X.columns))
    pipe.fit(X, y)
    return pipe


def feature_importances(tables, base, cutoff: int = 40, top: int = 14) -> pd.DataFrame:
    df = build_features(tables, base, cutoff)
    X, y = split_X_y(df)
    pipe = fit_full_tree(X, y)
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    imp = pd.DataFrame({"feature": names, "importance": clf.feature_importances_})
    imp = imp.sort_values("importance", ascending=False).head(top).reset_index(drop=True)
    imp.insert(0, "rank", imp.index + 1)
    imp["label"] = imp["feature"].map(_pretty)
    imp["importance"] = imp["importance"].round(3)
    return imp[["rank", "label", "feature", "importance"]]


# --------------------------------------------------------------------------- #
# Raw-unit display tree (Figure 6) and rule export
# --------------------------------------------------------------------------- #
def _raw_preprocessor(feature_cols):
    cat = [c for c in feature_cols if c in config.CATEGORICAL_FEATURES]
    num = [c for c in feature_cols if c not in config.CATEGORICAL_FEATURES]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = SimpleImputer(strategy="median")  # impute, but DO NOT scale
    return ColumnTransformer(
        [("cat", cat_pipe, cat), ("num", num_pipe, num)],
        remainder="drop", verbose_feature_names_out=False)


def fit_display_tree(tables, base, cutoff: int = 40, max_depth: int = 3):
    """Depth-limited tree on raw (unscaled) features -> natural-unit thresholds.
    Returns (clf, feature_names, X_raw_columns, prep)."""
    df = build_features(tables, base, cutoff)
    X, y = split_X_y(df)
    prep = _raw_preprocessor(list(X.columns))
    Xt = prep.fit_transform(X)
    names = list(prep.get_feature_names_out())
    clf = DecisionTreeClassifier(criterion="gini", max_depth=max_depth,
                                 min_samples_leaf=50, random_state=config.SEED)
    clf.fit(Xt, y)
    return clf, names, prep, y


def export_rules(tables, base, cutoff: int = 40, max_depth: int = 3) -> str:
    clf, names, _, _ = fit_display_tree(tables, base, cutoff, max_depth)
    pretty = [_pretty(n) for n in names]
    return export_text(clf, feature_names=pretty, show_weights=True)


def full_tree_stats(tables, base, cutoff: int = 40) -> dict:
    df = build_features(tables, base, cutoff)
    X, y = split_X_y(df)
    clf = fit_full_tree(X, y).named_steps["clf"]
    return {"depth": clf.get_depth(), "n_leaves": clf.get_n_leaves()}
