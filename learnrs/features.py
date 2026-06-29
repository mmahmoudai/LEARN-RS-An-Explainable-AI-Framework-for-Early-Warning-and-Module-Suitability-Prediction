"""Leakage-safe, cutoff-aware feature engineering (Sections 5.4-5.5, Appendix A).

For a cutoff day ``tau`` every feature is computed using only information
observable on or before ``tau``: VLE clicks with ``date <= tau`` and assessment
submissions with ``date_submitted <= tau``.  ``tau=None`` is the full-course
(inflated upper-bound) configuration.

The module produces exactly the 33 raw leakage-safe columns of the headline
model, grouped 11 (demo) / 10 (engagement) / 4 (proxies) / 8 (academic).  The
ablation-only ``alignment`` feature is computed train-only in :mod:`ablation`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import KEY


# --------------------------------------------------------------------------- #
# VLE engagement (10) + behavioural Kolb proxies (4)
# --------------------------------------------------------------------------- #
def _vle_features(student_vle: pd.DataFrame, module_len: pd.Series,
                  cutoff: int | None) -> pd.DataFrame:
    clicks = student_vle
    if cutoff is not None:
        clicks = clicks[clicks["date"] <= cutoff]
    clicks = clicks[["id_student", "code_module", "code_presentation",
                     "date", "sum_click", "activity_type", "kolb"]]

    g = clicks.groupby(KEY, observed=True)
    out = pd.DataFrame({
        "total_clicks": g["sum_click"].sum(),                # C_i
        "active_days": g["date"].nunique(),                  # D_i
        "distinct_activity_types": g["activity_type"].nunique(),
        "first_click_day": g["date"].min(),
        "last_click_day": g["date"].max(),
    })

    # SD of per-day click totals (Eq 1).  ddof=0 -> 0 for a single active day.
    daily = clicks.groupby(KEY + ["date"], observed=True)["sum_click"].sum()
    out["click_std"] = daily.groupby(KEY, observed=True).std(ddof=0)

    # mean click intensity and coefficient of variation (Eq 1)
    out["click_mean"] = out["total_clicks"] / out["active_days"]
    out["click_cv"] = np.where(out["click_mean"] > 0,
                               out["click_std"] / out["click_mean"], 0.0)

    # activity entropy over activity-type click shares (Eq 2)
    by_act = (clicks.groupby(KEY + ["activity_type"], observed=True)["sum_click"]
              .sum().rename("c_a").reset_index())
    by_act = by_act.merge(out["total_clicks"].rename("C"), left_on=KEY,
                          right_index=True)
    by_act = by_act[by_act["c_a"] > 0]
    p = by_act["c_a"] / by_act["C"]
    by_act["term"] = -p * np.log(p)
    out["activity_entropy"] = by_act.groupby(KEY, observed=True)["term"].sum()

    # behavioural Kolb proxies: click sums within each activity group (Eq 4)
    by_kolb = (clicks.groupby(KEY + ["kolb"], observed=True)["sum_click"]
               .sum().unstack("kolb", fill_value=0))
    for dim in ("CE", "RO", "AC", "AE"):
        out[f"{dim}_proxy"] = by_kolb[dim] if dim in by_kolb.columns else 0

    # study-habit consistency (Eq 3): active days / module length in [0, 1]
    out = out.join(module_len.rename("mlen"))
    out["study_habit_consistency"] = out["active_days"] / out["mlen"]
    out = out.drop(columns=["mlen"])
    return out


# --------------------------------------------------------------------------- #
# Academic performance (8)
# --------------------------------------------------------------------------- #
def _ols_slope(df: pd.DataFrame) -> pd.Series:
    """OLS slope of score vs submission day per key (closed form), 0 if <2."""
    s = df.dropna(subset=["score"])
    n = s.groupby(KEY)["score"].size()
    sx = s.groupby(KEY)["date_submitted"].sum()
    sy = s.groupby(KEY)["score"].sum()
    sxx = s.assign(xx=s["date_submitted"] ** 2).groupby(KEY)["xx"].sum()
    sxy = s.assign(xy=s["date_submitted"] * s["score"]).groupby(KEY)["xy"].sum()
    denom = n * sxx - sx ** 2
    slope = (n * sxy - sx * sy) / denom.where(denom != 0, np.nan)
    slope = slope.where(n >= 2, 0.0).fillna(0.0)
    return slope


def _assessment_features(sa: pd.DataFrame, cutoff: int | None) -> pd.DataFrame:
    sub = sa
    if cutoff is not None:
        sub = sub[sub["date_submitted"] <= cutoff]
    sub = sub[KEY + ["date_submitted", "score", "weight", "due_date"]]

    g = sub.groupby(KEY, observed=True)
    out = pd.DataFrame({
        "n_assess_submitted": g.size(),
        "mean_score": g["score"].mean(),
    })

    # weighted mean (Eq 5) over rows with both score and weight present
    wv = sub.dropna(subset=["score", "weight"]).copy()
    wv["ws"] = wv["weight"] * wv["score"]
    sum_ws = wv.groupby(KEY)["ws"].sum()
    sum_w = wv.groupby(KEY)["weight"].sum()
    out["weighted_score"] = sum_ws / sum_w.where(sum_w != 0, np.nan)

    # first / last submitted score (earliest / latest dated non-null score)
    sv = (sub.dropna(subset=["score"])
          .sort_values(["date_submitted", "score"]))
    fg = sv.groupby(KEY)["score"]
    out["first_score"] = fg.first()
    out["last_score"] = fg.last()

    # on-time submission rate over rows with a known due date
    ot = sub.dropna(subset=["due_date"]).copy()
    ot["on_time"] = (ot["date_submitted"] <= ot["due_date"]).astype(float)
    out["on_time_rate"] = ot.groupby(KEY)["on_time"].mean()

    out["score_trend"] = _ols_slope(sub)
    out["has_assessment"] = 1
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
# fill 0 (genuine zero / absence); day features get the sentinel; scores stay NaN
_FILL_ZERO = [
    "total_clicks", "active_days", "distinct_activity_types",
    "click_mean", "click_std", "click_cv", "activity_entropy",
    "study_habit_consistency", "CE_proxy", "RO_proxy", "AC_proxy", "AE_proxy",
    "n_assess_submitted", "score_trend", "has_assessment",
]
_FILL_SENTINEL = ["first_click_day", "last_click_day"]
# scores left NaN -> median-imputed train-only in the pipeline (Section 5.4.1)
_KEEP_NAN = ["mean_score", "weighted_score", "first_score", "last_score",
             "on_time_rate"]


def build_features(tables: dict[str, pd.DataFrame], base: pd.DataFrame,
                   cutoff: int | None) -> pd.DataFrame:
    """Return base (demo + key + target) joined with engagement, proxy and
    academic features computed at ``cutoff``.  One row per learner-module-
    presentation, all 32,593 kept."""
    module_len = base.set_index(KEY)["module_presentation_length"]

    vle = _vle_features(tables["student_vle"], module_len, cutoff)
    acad = _assessment_features(tables["student_assessment"], cutoff)

    df = base.set_index(KEY)
    df = df.join(vle).join(acad)

    for c in _FILL_ZERO:
        df[c] = df[c].fillna(0)
    for c in _FILL_SENTINEL:
        df[c] = df[c].fillna(config.NO_CLICK_DAY)
    df["has_assessment"] = df["has_assessment"].astype(int)
    # _KEEP_NAN columns intentionally left with NaN for in-pipeline imputation
    for c in _KEEP_NAN:
        if c not in df.columns:
            df[c] = np.nan

    return df.reset_index()


def split_X_y(df: pd.DataFrame, feature_cols: list[str] | None = None):
    """Return (X, y) for modelling. ``feature_cols`` defaults to the 33-feature
    headline set."""
    cols = feature_cols if feature_cols is not None else config.ALL_FEATURES
    return df[cols].copy(), df["suitable"].to_numpy()
