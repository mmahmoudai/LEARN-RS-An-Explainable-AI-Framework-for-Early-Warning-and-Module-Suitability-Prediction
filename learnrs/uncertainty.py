"""Uncertainty and statistical comparison (Table 10, Section 5.11.8).

Repeated stratified 5-fold CV (3 repeats -> 15 paired fold estimates) gives a
mean, SD and 95% interval of macro-F1 per model.  The interpretable Decision
Tree is compared to the strongest black box (Gradient Boosting) with the
Nadeau-Bengio corrected resampled paired t-test, which corrects the optimistic
variance from overlapping training sets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config
from .models import make_model

# Models carried in the repeated-CV table (Table 10).
REPEATED_MODELS = ["Logistic Regression", "Decision Tree (LEARN-RS)",
                   "Random Forest", "Gradient Boosting"]


def paired_fold_f1(X, y, models=None, n_splits=5, n_repeats=3) -> dict:
    """Per-fold macro-F1 for each model on identical folds (so differences are
    paired).  Returns {model_name: np.ndarray of n_splits*n_repeats values}."""
    models = models or REPEATED_MODELS
    rcv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                  random_state=config.SEED)
    scores = {m: [] for m in models}
    cols = list(X.columns)
    for tr, te in rcv.split(X, y):
        for m in models:
            pipe = make_model(m, cols)
            pipe.fit(X.iloc[tr], y[tr])
            scores[m].append(f1_score(y[te], pipe.predict(X.iloc[te]), average="macro"))
    return {m: np.array(v) for m, v in scores.items()}


def summarise(scores: dict) -> pd.DataFrame:
    rows = []
    for m, v in scores.items():
        mean, sd = float(np.mean(v)), float(np.std(v, ddof=1))
        rows.append({
            "Model": m, "mean": round(mean, 3), "sd": round(sd, 3),
            "ci_low": round(mean - 1.96 * sd, 3),
            "ci_high": round(mean + 1.96 * sd, 3),
        })
    return pd.DataFrame(rows)


def nadeau_bengio_ttest(scores_a: np.ndarray, scores_b: np.ndarray,
                        n_splits: int = 5) -> dict:
    """Corrected resampled paired t-test (Nadeau & Bengio, 2003).

    Variance of the J fold-differences is inflated by (1/J + n_test/n_train);
    for k-fold, n_test/n_train = 1/(k-1).  Returns t, dof, two-sided p and the
    corrected 95% CI of the mean difference (b - a).
    """
    d = scores_b - scores_a
    J = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    correction = 1.0 / J + 1.0 / (n_splits - 1)   # 1/15 + 1/4
    se = np.sqrt(correction * var_d)
    dof = J - 1
    t = mean_d / se if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(t), dof))
    tcrit = stats.t.ppf(0.975, dof)
    return {
        "mean_diff": mean_d, "t": float(t), "dof": dof, "p_value": p,
        "ci_low": mean_d - tcrit * se, "ci_high": mean_d + tcrit * se,
    }
