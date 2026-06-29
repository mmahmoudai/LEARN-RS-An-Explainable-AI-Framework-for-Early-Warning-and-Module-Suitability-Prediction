"""Cutoff-sensitivity analysis (Table 14, Section 6.7).

Runs the tuned LEARN-RS tree at each feature cutoff (days 20/40/60 and full
course) under stratified 5-fold CV, reporting aggregated out-of-fold accuracy,
macro-F1 and ROC-AUC.  Macro-F1 rises monotonically with observed behaviour;
the full-course point is an inflated upper bound.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .evaluate import evaluate_model, stratified_cv
from .features import build_features, split_X_y


def run_cutoff_sensitivity(tables, base, cutoffs=None) -> pd.DataFrame:
    cutoffs = cutoffs if cutoffs is not None else config.CUTOFFS
    rows = []
    for c in cutoffs:
        df = build_features(tables, base, c)
        X, y = split_X_y(df)
        m = evaluate_model("Decision Tree (LEARN-RS)", X, y, stratified_cv(), None)
        rows.append({
            "cutoff": "full" if c is None else f"day{c}",
            "acc": round(m["acc"], 3),
            "macro_f1": round(m["macro_f1"], 3),
            "roc_auc": round(m["roc_auc"], 3),
        })
    return pd.DataFrame(rows)
