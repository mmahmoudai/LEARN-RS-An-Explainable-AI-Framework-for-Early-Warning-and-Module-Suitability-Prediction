"""Cross-validation schemes, metrics and the model-comparison routines.

Three CV schemes (Section 5.11.3): stratified 5-fold (shuffled, seed 42),
learner-grouped 5-fold (no learner in both train and test), and
leave-one-module-out.  Two reporting styles are used:
the Fig 7 confusion matrix / per-class metrics (``confusion_and_perclass``) and
the cutoff and ablation tables use *aggregated* out-of-fold predictions, while
the CV-comparison Tables 9/12 (``cv_fold_means``) and the repeated-CV Table 10
(``uncertainty.paired_fold_f1``) use the *mean of per-fold* scores.  The two
coincide for stratified folds but diverge for leave-one-module-out, where the
per-fold mean weights each module equally (the demanding generalisation figure).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from joblib import Parallel, delayed
from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut,
                                     StratifiedKFold)

from . import config
from .models import MODEL_ORDER, make_model

# Cap fold parallelism: n_jobs=-1 spawns one worker per core, and with the RBF
# SVM each worker copies the data and a large kernel cache -> memory spikes that
# can get the process killed.  4 keeps peak memory bounded.
N_JOBS = 4


# --------------------------------------------------------------------------- #
# CV scheme factories
# --------------------------------------------------------------------------- #
def stratified_cv(n_splits: int = 5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True,
                           random_state=config.SEED)


def learner_grouped_cv(n_splits: int = 5):
    return GroupKFold(n_splits=n_splits)


def module_grouped_cv():
    # leave-one-module-out: one fold per module (7 modules)
    return LeaveOneGroupOut()


# --------------------------------------------------------------------------- #
# Out-of-fold prediction + scoring
# --------------------------------------------------------------------------- #
def _fit_fold(name, cols, X, y, tr, te):
    """Fit one fold once; return (test_idx, class_preds, positive-class scores)."""
    model = make_model(name, cols)
    model.fit(X.iloc[tr], y[tr])
    pred = model.predict(X.iloc[te])
    if name == "Majority Class":
        score = np.full(len(te), float(np.mean(y[tr])))   # ROC-AUC -> 0.5
    elif name == "SVM (RBF)":
        score = model.decision_function(X.iloc[te])
    else:
        score = model.predict_proba(X.iloc[te])[:, 1]
    return te, pred, score


def _oof_predictions(name, X, y, cv, groups):
    """Aggregated out-of-fold class predictions and positive-class scores.

    Folds are fit once each (predict + score from the same model) and run in
    parallel -- important because the RBF SVM is the costly model.
    """
    cols = list(X.columns)
    splits = list(cv.split(X, y, groups))
    results = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_fold)(name, cols, X, y, tr, te) for tr, te in splits)
    y_pred = np.empty(len(y), dtype=int)
    y_score = np.empty(len(y), dtype=float)
    for te, pred, score in results:
        y_pred[te] = pred
        y_score[te] = score
    return y_pred, y_score


def metrics_from_oof(y, y_pred, y_score) -> dict:
    return {
        "acc": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y, y_score),
    }


def evaluate_model(name, X, y, cv, groups=None) -> dict:
    """Aggregated out-of-fold metrics (used for the headline / cutoff tables)."""
    y_pred, y_score = _oof_predictions(name, X, y, cv, groups)
    return metrics_from_oof(y, y_pred, y_score)


def cv_fold_means(name, X, y, cv, groups=None) -> dict:
    """Mean of per-fold accuracy / macro-F1 / ROC-AUC.

    This is the cross-validation reporting style for Tables 9 and 12: each fold
    is scored independently and the scores are averaged.  For stratified folds it
    coincides with the aggregated out-of-fold value, but for leave-one-module-out
    it weights every module equally -- the demanding generalisation setting
    (Section 6.5).
    """
    cols = list(X.columns)
    splits = list(cv.split(X, y, groups))
    res = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_fold)(name, cols, X, y, tr, te) for tr, te in splits)
    accs, f1s, aucs = [], [], []
    for te, pred, score in res:
        yt = y[te]
        accs.append(accuracy_score(yt, pred))
        f1s.append(f1_score(yt, pred, average="macro"))
        aucs.append(roc_auc_score(yt, score) if len(np.unique(yt)) > 1 else np.nan)
    return {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s)),
            "roc_auc": float(np.nanmean(aucs))}


# --------------------------------------------------------------------------- #
# Table 9 / 12: all models under the CV schemes
# --------------------------------------------------------------------------- #
def model_comparison(X, y, groups_learner, groups_module, models=None,
                     checkpoint: str | None = None) -> pd.DataFrame:
    """All models under the three CV schemes (Tables 9/12), mean-of-per-fold.

    The RBF SVM is slow, so results are checkpointed per model: if ``checkpoint``
    exists its rows are reused and only the remaining models are computed,
    making the run resumable after an interruption.
    """
    import os
    import sys

    models = models or MODEL_ORDER
    done = {}
    if checkpoint and os.path.exists(checkpoint):
        for _, r in pd.read_csv(checkpoint).iterrows():
            done[r["Model"]] = r.to_dict()

    rows = []
    for name in models:
        if name in done:
            rows.append(done[name])
            print(f"    [cached] {name}", flush=True)
            continue
        strat = cv_fold_means(name, X, y, stratified_cv(), None)
        learner = cv_fold_means(name, X, y, learner_grouped_cv(), groups_learner)
        module = cv_fold_means(name, X, y, module_grouped_cv(), groups_module)
        rows.append({
            "Model": name,
            "strat_acc": strat["acc"], "strat_f1": strat["macro_f1"],
            "strat_auc": strat["roc_auc"],
            "learner_f1": learner["macro_f1"],
            "module_f1": module["macro_f1"], "module_auc": module["roc_auc"],
        })
        print(f"    [done] {name}: strat_f1={rows[-1]['strat_f1']:.3f} "
              f"module_f1={rows[-1]['module_f1']:.3f} "
              f"module_auc={rows[-1]['module_auc']:.3f}", flush=True)
        if checkpoint:                       # persist after each model
            pd.DataFrame(rows).to_csv(checkpoint, index=False)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Confusion matrix + per-class metrics (Fig 7, Section 6.3)
# --------------------------------------------------------------------------- #
def confusion_and_perclass(name, X, y) -> dict:
    y_pred, _ = _oof_predictions(name, X, y, stratified_cv(), None)
    cm = confusion_matrix(y, y_pred)  # rows=actual [0=not,1=suit], cols=pred
    prec, rec, f1, _ = precision_recall_fscore_support(y, y_pred, labels=[0, 1])
    return {
        "cm": cm,
        "not_suitable": {"precision": prec[0], "recall": rec[0], "f1": f1[0]},
        "suitable": {"precision": prec[1], "recall": rec[1], "f1": f1[1]},
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro"),
    }

# Table 10 (per-fold macro-F1 over repeated stratified CV) lives in
# uncertainty.paired_fold_f1, which also returns paired scores for the
# Nadeau-Bengio test.
