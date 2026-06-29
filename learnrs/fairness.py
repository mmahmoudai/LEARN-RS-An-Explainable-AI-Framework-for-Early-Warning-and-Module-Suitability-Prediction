"""Empirical subgroup fairness audit (Table 17, Appendix B, Section 7.5).

Audits the day-40 Decision Tree on aggregated out-of-fold stratified
predictions.  For every sensitive attribute and each subgroup with >=200
records we compute accuracy, macro-F1, recall of the not-suitable (high-risk)
class, and false-positive / false-negative rates (positive class = suitable),
then report the largest between-subgroup gap per attribute.

  parity gap     = range of the predicted-suitable rate across subgroups
  equal-opp gap  = range of recall on the suitable class
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from .evaluate import stratified_cv
from .features import build_features, split_X_y
from .models import make_model

# attribute label -> raw column
ATTRS = {
    "Gender": "gender",
    "Disability": "disability",
    "Age band": "age_band",
    "IMD band": "imd_band",
    "Highest education": "highest_education",
    "Region": "region",
}


def _normalise_imd(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("%", "", regex=False).str.strip()


def _subgroup_metrics(g: pd.DataFrame) -> dict:
    yt, yp = g["y"].to_numpy(), g["pred"].to_numpy()
    n0 = max((yt == 0).sum(), 1)
    n1 = max((yt == 1).sum(), 1)
    return {
        "n": len(g),
        "acc": (yt == yp).mean(),
        "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
        "recall_not_suitable": ((yt == 0) & (yp == 0)).sum() / n0,
        "recall_suitable": ((yt == 1) & (yp == 1)).sum() / n1,   # equal-opportunity
        "fpr": ((yt == 0) & (yp == 1)).sum() / n0,
        "fnr": ((yt == 1) & (yp == 0)).sum() / n1,
        "pred_suitable_rate": (yp == 1).mean(),
        "base_suitable_rate": (yt == 1).mean(),
    }


def fairness_audit(tables, base, cutoff: int = 40, min_n: int = 200):
    """Return (summary_table, per_subgroup_detail)."""
    df = build_features(tables, base, cutoff)
    X, y = split_X_y(df)
    y_pred = cross_val_predict(make_model("Decision Tree (LEARN-RS)", list(X.columns)),
                               X, y, cv=stratified_cv(), n_jobs=-1)
    work = df.copy()
    work["y"] = y
    work["pred"] = y_pred

    summary, detail = [], []
    for label, col in ATTRS.items():
        sub = work.copy()
        if col == "imd_band":
            sub = sub[sub[col].notna()].copy()
            sub[col] = _normalise_imd(sub[col])
        per = []
        for gval, gg in sub.groupby(col, observed=True):
            if len(gg) < min_n:
                continue
            m = _subgroup_metrics(gg)
            m["attribute"], m["group"] = label, str(gval)
            per.append(m)
            detail.append(m)
        if not per:
            continue
        p = pd.DataFrame(per)
        summary.append({
            "Attribute": label,
            "Groups": len(per),
            "acc_gap": round(p["acc"].max() - p["acc"].min(), 3),
            "macro_f1_gap": round(p["macro_f1"].max() - p["macro_f1"].min(), 3),
            "parity_gap": round(p["pred_suitable_rate"].max() - p["pred_suitable_rate"].min(), 3),
            "eq_opp_gap": round(p["recall_suitable"].max() - p["recall_suitable"].min(), 3),
        })
    return pd.DataFrame(summary), pd.DataFrame(detail)
