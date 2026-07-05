#!/usr/bin/env python
"""Reviewer-requested robustness analyses (major-revision items 1, 2, 4).

New, additive analyses only -- nothing in outputs/tables or results.json is
touched.  Everything uses the package's own pipeline: build_features, the
shared preprocessor, the selected day-40 Decision Tree (gini, depth 8,
min-leaf 50, seed 42) and aggregated out-of-fold predictions from stratified
5-fold CV, exactly as in the published cutoff/ablation tables.

R0  same-run reference: full-cohort day-20/40/60 metrics (context for deltas).
R1  cohort-restricted cutoffs: drop learners with date_unregistration <= cutoff.
R2  outcome-separated recall at day 40: Withdrawn vs Fail detection rates,
    on the full cohort and on the restricted (not-yet-withdrawn) cohort.
R3  no-demographics model at day 40: engagement + academic + Kolb proxies
    (22 raw features; the paper's own feature-group taxonomy), full and
    restricted cohorts.

Writes outputs/review_robustness/review_robustness.json (+ CSVs).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from learnrs import config, data
from learnrs.features import build_features, split_X_y
from learnrs.models import make_model

OUT = os.path.join(config.OUTPUT_DIR, "review_robustness")
os.makedirs(OUT, exist_ok=True)

NO_DEMO_COLS = (config.ENGAGEMENT_FEATURES + config.ACADEMIC_FEATURES
                + config.PROXY_FEATURES)  # 22 raw features, group taxonomy


def oof_eval(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Aggregated out-of-fold DT metrics + per-row predictions."""
    X, y = split_X_y(df, feature_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    pred = np.empty(len(y), dtype=int)
    proba = np.empty(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        m = make_model("Decision Tree (LEARN-RS)", feature_cols)
        m.fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
        proba[te] = m.predict_proba(X.iloc[te])[:, 1]
    maj = int(round(np.mean(y)))  # majority-class label
    return {
        "n": int(len(y)),
        "suitable_rate": round(float(np.mean(y)), 3),
        "acc": round(float(accuracy_score(y, pred)), 3),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
        "roc_auc": round(float(roc_auc_score(y, proba)), 3),
        "majority_macro_f1": round(float(
            f1_score(y, np.full_like(y, maj), average="macro")), 3),
        "_pred": pred,
    }


def outcome_recall(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Detection rate (predicted not-suitable) separately for Withdrawn/Fail."""
    out = {}
    fr = df["four_class"].to_numpy()
    for cls in ("Withdrawn", "Fail"):
        mask = fr == cls
        out[cls] = {"n": int(mask.sum()),
                    "recall_not_suitable": round(float(np.mean(pred[mask] == 0)), 3)}
    ns = np.isin(fr, ("Withdrawn", "Fail"))
    out["NotSuitable_overall"] = {"n": int(ns.sum()),
                                  "recall": round(float(np.mean(pred[ns] == 0)), 3)}
    return out


def main() -> None:
    tables, base = data.get_data()

    # withdrawal dates keyed by learner-module-presentation
    reg_key = "student_registration" if "student_registration" in tables else \
              next(k for k in tables if "registration" in k)
    reg = tables[reg_key][["code_module", "code_presentation", "id_student",
                           "date_unregistration"]]

    results: dict = {"note": ("Additive robustness analyses; the published "
                              "headline values are unchanged. Same pipeline, "
                              "seed 42, selected day-40 DT, stratified 5-fold "
                              "aggregated out-of-fold predictions.")}

    r1_rows, r0_rows = [], []
    day40_frames = {}
    for cutoff in (20, 40, 60):
        df = build_features(tables, base, cutoff).reset_index()
        df = df.merge(reg, on=["code_module", "code_presentation", "id_student"],
                      how="left")

        full = oof_eval(df, config.ALL_FEATURES)
        if cutoff == 40:
            day40_frames["full"] = (df, full["_pred"])
        r0_rows.append({"cutoff": cutoff, **{k: v for k, v in full.items()
                                             if not k.startswith("_")}})

        excl_mask = df["date_unregistration"].notna() & \
                    (df["date_unregistration"] <= cutoff)
        kept = df.loc[~excl_mask].reset_index(drop=True)
        wd_share = float((df.loc[excl_mask, "four_class"] == "Withdrawn").mean()) \
            if excl_mask.any() else float("nan")
        rest = oof_eval(kept, config.ALL_FEATURES)
        if cutoff == 40:
            day40_frames["restricted"] = (kept, rest["_pred"])
        r1_rows.append({"cutoff": cutoff,
                        "n_excluded": int(excl_mask.sum()),
                        "excluded_withdrawn_share": round(wd_share, 3),
                        **{k: v for k, v in rest.items() if not k.startswith("_")}})
        print(f"[cutoff {cutoff}] full f1={full['macro_f1']} auc={full['roc_auc']} | "
              f"excluded={int(excl_mask.sum())} -> restricted f1={rest['macro_f1']} "
              f"auc={rest['roc_auc']} (n={rest['n']}, baseline {rest['majority_macro_f1']})",
              flush=True)

    results["R0_same_run_reference_full_cohort"] = r0_rows
    results["R1_cohort_restricted"] = r1_rows

    # R2: Withdrawn vs Fail detection at day 40
    df40, pred40 = day40_frames["full"]
    kept40, predk40 = day40_frames["restricted"]
    results["R2_outcome_separated_day40"] = {
        "full_cohort": outcome_recall(df40, pred40),
        "restricted_cohort_future_only": outcome_recall(kept40, predk40),
    }
    print("[R2]", json.dumps(results["R2_outcome_separated_day40"]), flush=True)

    # R3: no-demographics model (day 40)
    nd_full = oof_eval(df40, NO_DEMO_COLS)
    nd_rest = oof_eval(kept40, NO_DEMO_COLS)
    results["R3_no_demographics_day40"] = {
        "feature_count": len(NO_DEMO_COLS),
        "full_cohort": {k: v for k, v in nd_full.items() if not k.startswith("_")},
        "restricted_cohort": {k: v for k, v in nd_rest.items() if not k.startswith("_")},
    }
    print(f"[R3] no-demo full f1={nd_full['macro_f1']} auc={nd_full['roc_auc']} | "
          f"restricted f1={nd_rest['macro_f1']} auc={nd_rest['roc_auc']}", flush=True)

    with open(os.path.join(OUT, "review_robustness.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    pd.DataFrame(r1_rows).to_csv(os.path.join(OUT, "cohort_restricted.csv"),
                                 index=False)
    pd.DataFrame(r0_rows).to_csv(os.path.join(OUT, "same_run_reference.csv"),
                                 index=False)
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
