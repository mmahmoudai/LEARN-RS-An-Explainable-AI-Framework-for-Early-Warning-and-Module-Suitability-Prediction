"""Central configuration for LEARN-RS.

A single source of truth for the constants the pipeline depends on: the random
seed, the prediction cutoffs, the Kolb activity-type grouping (Table 7), the
leakage-safe feature groups, and the model settings (Table 11).
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------- #
# Paths and global random seed
# --------------------------------------------------------------------------- #
SEED = 42  # used everywhere a random_state is accepted

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "oulad")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# --------------------------------------------------------------------------- #
# Prediction cutoffs (days from module start).  ``None`` == full course.
# Day 40 is the headline early-warning operating point (Section 5.11.1).
# --------------------------------------------------------------------------- #
CUTOFFS = [20, 40, 60, None]
HEADLINE_CUTOFF = 40

# Sentinel for "no VLE click on or before the cutoff" first/last-click-day
# features.  It marks *missingness* rather than a real day; a learner with no
# clicks falls below the recency split thresholds (~14.5 / 32.5) at the day-40
# operating point and routes to the not-suitable region.  The tree is
# scale-invariant, so the exact sentinel value is immaterial to the model.
NO_CLICK_DAY = -1

# --------------------------------------------------------------------------- #
# Target (Section 5.2): binary suitability == 1 iff Pass or Distinction.
# --------------------------------------------------------------------------- #
SUITABLE_RESULTS = ("Pass", "Distinction")
FOUR_CLASS_ORDER = ("Withdrawn", "Fail", "Pass", "Distinction")

# --------------------------------------------------------------------------- #
# Kolb experiential-learning proxies (Table 7): a *behavioural* grouping of the
# 20 OULAD VLE activity types into CE / RO / AC / AE.  Carries no psychometric
# interpretation.  This must exactly partition vle.activity_type (asserted).
# --------------------------------------------------------------------------- #
KOLB_GROUPS = {
    "CE": ["oucollaborate", "ouelluminate", "ouwiki", "sharedsubpage"],
    "RO": ["forumng", "homepage", "repeatactivity", "folder"],
    "AC": ["oucontent", "resource", "subpage", "url", "page",
           "glossary", "dualpane", "htmlactivity"],
    "AE": ["quiz", "externalquiz", "dataplus", "questionnaire"],
}
# flat activity_type -> dimension map
KOLB_MAP = {act: dim for dim, acts in KOLB_GROUPS.items() for act in acts}

# --------------------------------------------------------------------------- #
# Leakage-safe feature groups (Appendix A; counts behind Table 13's ``n``).
# Defined on RAW column names *before* one-hot expansion: 11 / 10 / 4 / 8 (+1).
# --------------------------------------------------------------------------- #
DEMO_FEATURES = [
    "gender", "region", "highest_education", "imd_band", "age_band",
    "disability", "num_of_prev_attempts", "studied_credits",
    "date_registration", "code_module", "module_presentation_length",
]  # 11

ENGAGEMENT_FEATURES = [
    "total_clicks", "active_days", "distinct_activity_types",
    "first_click_day", "last_click_day", "click_mean", "click_std",
    "click_cv", "activity_entropy", "study_habit_consistency",
]  # 10

PROXY_FEATURES = ["CE_proxy", "RO_proxy", "AC_proxy", "AE_proxy"]  # 4

ACADEMIC_FEATURES = [
    "n_assess_submitted", "mean_score", "first_score", "last_score",
    "weighted_score", "on_time_rate", "score_trend", "has_assessment",
]  # 8

ALIGNMENT_FEATURE = ["alignment"]  # 1, ablation A8 only (train-only per fold)

# Full leakage-safe feature set used by the headline model (33 raw columns).
ALL_FEATURES = DEMO_FEATURES + ENGAGEMENT_FEATURES + PROXY_FEATURES + ACADEMIC_FEATURES

# Categorical (one-hot) columns; everything else in a group is numeric.
CATEGORICAL_FEATURES = [
    "gender", "region", "highest_education", "imd_band",
    "age_band", "disability", "code_module",
]

FEATURE_GROUPS = {
    "demo": DEMO_FEATURES,
    "engagement": ENGAGEMENT_FEATURES,
    "proxies": PROXY_FEATURES,
    "academic": ACADEMIC_FEATURES,
    "alignment": ALIGNMENT_FEATURE,
}

# Ablation configurations (Table 13).  Each maps to the feature groups it uses
# and the raw-feature count ``n`` for that configuration.
ABLATIONS = {
    "A0": (["demo"], 11),
    "A1": (["proxies"], 4),
    "A2": (["engagement"], 10),
    "A3": (["academic"], 8),
    "A4": (["demo", "engagement"], 21),
    "A5": (["demo", "academic"], 19),
    "A6": (["proxies", "engagement"], 14),
    "A7a": (["demo", "engagement", "academic"], 29),
    "A7": (["demo", "engagement", "academic", "proxies"], 33),
    "A8": (["demo", "engagement", "academic", "proxies", "alignment"], 34),
}

# --------------------------------------------------------------------------- #
# Decision-tree grid (Table 11) and the day-40 selected configuration.
# --------------------------------------------------------------------------- #
DT_GRID = {
    "clf__criterion": ["gini", "entropy"],
    "clf__max_depth": [3, 4, 5, 6, 8, 10, None],
    "clf__min_samples_leaf": [1, 5, 10, 20, 50],
    "clf__class_weight": [None, "balanced"],
}
# Grid configuration selected at the day-40 cutoff (Section 5.7).
DT_SELECTED_DAY40 = {
    "clf__criterion": "gini",
    "clf__max_depth": 8,
    "clf__min_samples_leaf": 50,
}

# Human-readable labels for one-hot / engineered columns, used by the feature
# importance table and the decision-rule export.
PRETTY_NAMES = {
    "last_click_day": "Last click day (engagement recency)",
    "weighted_score": "Weighted assessment score",
    "has_assessment": "Assessment-present indicator",
    "mean_score": "Mean assessment score",
    "study_habit_consistency": "Study-habit consistency",
    "on_time_rate": "On-time submission rate",
    "active_days": "Active days",
    "first_click_day": "First click day",
    "n_assess_submitted": "Assessments submitted (count)",
    "click_cv": "Click-count CV",
    "num_of_prev_attempts": "Prior attempts",
}
