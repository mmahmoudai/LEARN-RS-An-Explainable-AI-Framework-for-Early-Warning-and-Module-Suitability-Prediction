"""OULAD ingestion and target construction.

Loads the seven OULAD CSVs, builds the modelling index (one row per
learner-module-presentation, Section 5.2), and derives the leakage-safe
target.  The final result and the unregistration date are used ONLY here, to
build the label -- they never enter the feature space (Section 5.4.1).
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config

KEY = ["id_student", "code_module", "code_presentation"]


# --------------------------------------------------------------------------- #
# Raw table loading
# --------------------------------------------------------------------------- #
def _path(data_dir: str, name: str) -> str:
    return os.path.join(data_dir, name)


def load_tables(data_dir: str | None = None) -> dict[str, pd.DataFrame]:
    """Load the OULAD tables we need, with memory-frugal dtypes.

    studentVle is ~10.6M rows / ~430MB on disk; we read only the needed columns
    and attach the VLE ``activity_type`` once so downstream cutoff aggregation is
    a cheap filter+groupby.
    """
    data_dir = data_dir or config.DATA_DIR

    student_info = pd.read_csv(_path(data_dir, "studentInfo.csv"))
    registration = pd.read_csv(_path(data_dir, "studentRegistration.csv"))
    courses = pd.read_csv(_path(data_dir, "courses.csv"))
    assessments = pd.read_csv(_path(data_dir, "assessments.csv"))
    student_assessment = pd.read_csv(_path(data_dir, "studentAssessment.csv"))
    vle = pd.read_csv(_path(data_dir, "vle.csv"))

    student_vle = pd.read_csv(
        _path(data_dir, "studentVle.csv"),
        usecols=["code_module", "code_presentation", "id_student",
                 "id_site", "date", "sum_click"],
        dtype={"id_student": "int32", "id_site": "int32",
               "date": "int32", "sum_click": "int32",
               "code_module": "category", "code_presentation": "category"},
    )
    # Attach activity_type (id_site is module/presentation specific) once.
    site_map = vle[["code_module", "code_presentation", "id_site", "activity_type"]]
    _n_clicks = len(student_vle)
    student_vle = student_vle.merge(
        site_map, on=["code_module", "code_presentation", "id_site"], how="left"
    )
    # Integrity: the (module, presentation, id_site) key must be unique in vle so
    # the left join cannot fan out clicks, and every click must resolve an
    # activity type (else proxy/entropy sums would silently drop clicks).
    assert len(student_vle) == _n_clicks, "studentVle x vle merge fanned out rows"
    assert student_vle["activity_type"].notna().all(), "unmatched id_site in vle merge"
    student_vle["activity_type"] = student_vle["activity_type"].astype("category")
    student_vle["kolb"] = student_vle["activity_type"].map(config.KOLB_MAP).astype("category")

    # Attach module/presentation + weight + due date to each submission once.
    sa = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation",
                     "assessment_type", "date", "weight"]],
        on="id_assessment", how="left",
    ).rename(columns={"date": "due_date"})

    return {
        "student_info": student_info,
        "registration": registration,
        "courses": courses,
        "assessments": assessments,
        "student_assessment": sa,
        "vle": vle,
        "student_vle": student_vle,
    }


# --------------------------------------------------------------------------- #
# Base index + target
# --------------------------------------------------------------------------- #
def build_base(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per learner-module-presentation with demographic / pre-enrolment
    fields, registration day, and module length -- plus the derived target.

    All 32,593 studentInfo rows are kept (no filtering); the key is unique.
    """
    si = tables["student_info"].copy()
    base = si.merge(
        tables["registration"][KEY + ["date_registration"]], on=KEY, how="left"
    ).merge(
        tables["courses"][["code_module", "code_presentation",
                           "module_presentation_length"]],
        on=["code_module", "code_presentation"], how="left",
    )

    # ---- Target (leakage source, used only here) ----
    base["suitable"] = base["final_result"].isin(config.SUITABLE_RESULTS).astype(int)
    # ``four_class`` is the secondary outcome label (Section 5.11.9),
    # retained for future analysis.  Like ``suitable`` it is a LABEL, never a
    # feature: every model selects inputs via the explicit allowlist
    # config.ALL_FEATURES (see features.split_X_y), so neither can leak.
    base["four_class"] = pd.Categorical(
        base["final_result"], categories=list(config.FOUR_CLASS_ORDER), ordered=True
    )
    # final_result / unregistration must never be features -> drop them now.
    base = base.drop(columns=["final_result"])
    if "date_unregistration" in base.columns:
        base = base.drop(columns=["date_unregistration"])
    return base


def assert_invariants(base: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    """Sanity-check the assembled dataset: record count, class balance, key
    uniqueness, and that the Kolb groups partition the VLE activity types."""
    n = len(base)
    assert n == 32593, f"expected 32593 records, got {n}"
    suit = int(base["suitable"].sum())
    assert suit == 15385, f"expected 15385 suitable, got {suit}"
    assert n - suit == 17208, f"expected 17208 not-suitable, got {n - suit}"
    assert not base.duplicated(KEY).any(), "modelling key is not unique"

    acts = set(tables["vle"]["activity_type"].dropna().unique())
    mapped = set(config.KOLB_MAP)
    assert acts == mapped, (
        f"Kolb groups must partition the 20 activity types; "
        f"unmapped={acts - mapped}, extra={mapped - acts}"
    )


@lru_cache(maxsize=1)
def get_data(data_dir: str | None = None):
    """Convenience: load tables + base once (cached)."""
    tables = load_tables(data_dir)
    base = build_base(tables)
    assert_invariants(base, tables)
    return tables, base
