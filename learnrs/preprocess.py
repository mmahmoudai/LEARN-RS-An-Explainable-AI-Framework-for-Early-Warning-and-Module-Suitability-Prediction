"""Train-only preprocessing pipeline (Sections 5.4.1, 5.5.1).

Categorical fields are one-hot encoded with unseen categories mapped to an
all-zero indicator (``handle_unknown='ignore'``); numeric fields are
median-imputed and standardised.  Every transform is fit inside the
cross-validation pipeline on training folds only, so held-out learners never
inform preprocessing.  The same preprocessor is shared by all eight models
(Table 11).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def make_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Build a ColumnTransformer for an arbitrary feature subset.

    Categorical vs numeric membership is derived from the column names so the
    same builder serves the full model and every ablation subset.
    """
    cat = [c for c in feature_cols if c in config.CATEGORICAL_FEATURES]
    num = [c for c in feature_cols if c not in config.CATEGORICAL_FEATURES]

    cat_pipe = Pipeline([
        # imd_band carries ~1k NaNs; constant fill keeps missingness explicit
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    transformers = []
    if cat:
        transformers.append(("cat", cat_pipe, cat))
    if num:
        transformers.append(("num", num_pipe, num))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
