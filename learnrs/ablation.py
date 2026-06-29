"""Ablation study A0-A8 (Table 13, Section 6.6).

Each configuration isolates one or more feature groups and is evaluated at the
day-40 cutoff with the tuned LEARN-RS tree (gini, depth 8, min-leaf 50), holding
the model fixed so the table isolates *feature* contributions.  Metrics are
aggregated out-of-fold (stratified 5-fold), matching the headline protocol.

A8 adds the leakage-controlled behavioural-alignment feature (Eq 6): the
per-module success prototype is estimated from training-fold suitable learners
only and applied to held-out learners, so the feature cannot leak the label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict

from . import config
from .evaluate import stratified_cv
from .models import make_model

_PROXY = config.PROXY_FEATURES


def _features_for(groups: list[str]) -> list[str]:
    cols = []
    for g in groups:
        if g == "alignment":
            continue  # handled separately (train-only)
        cols += config.FEATURE_GROUPS[g]
    return cols


def compute_alignment(proxies: np.ndarray, modules: np.ndarray,
                      y: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Cosine alignment (x100) of each learner's proxy vector to the success
    prototype of its module, estimated from training-fold suitable learners only.
    """
    align = np.zeros(len(proxies))
    for m in np.unique(modules):
        proto_rows = train_mask & (modules == m) & (y == 1)
        if proto_rows.sum() == 0:
            continue
        mu = proxies[proto_rows].mean(axis=0)
        mu_norm = np.linalg.norm(mu)
        if mu_norm == 0:
            continue
        idx = np.where(modules == m)[0]
        k = proxies[idx]
        k_norm = np.linalg.norm(k, axis=1)
        denom = k_norm * mu_norm
        cos = np.zeros(len(idx))
        nz = denom > 0
        cos[nz] = (k[nz] @ mu) / denom[nz]
        align[idx] = 100.0 * cos
    return align


def _oof_acc_f1(pipe, X, y) -> tuple[float, float]:
    y_pred = cross_val_predict(pipe, X, y, cv=stratified_cv(), n_jobs=-1)
    return accuracy_score(y, y_pred), f1_score(y, y_pred, average="macro")


def _a8_alignment_oof(df: pd.DataFrame, base_cols: list[str]) -> tuple[float, float]:
    """A8: manual stratified-5-fold OOF with a train-only alignment column."""
    y = df["suitable"].to_numpy()
    proxies = df[_PROXY].to_numpy(dtype=float)
    modules = df["code_module"].to_numpy()
    cols = base_cols + config.ALIGNMENT_FEATURE
    y_pred = np.empty(len(y), dtype=int)
    cv = stratified_cv()
    for tr, te in cv.split(df[base_cols], y):
        train_mask = np.zeros(len(y), dtype=bool)
        train_mask[tr] = True
        align = compute_alignment(proxies, modules, y, train_mask)
        X = df[base_cols].copy()
        X["alignment"] = align
        pipe = make_model("Decision Tree (LEARN-RS)", cols)
        pipe.fit(X.iloc[tr], y[tr])
        y_pred[te] = pipe.predict(X.iloc[te])
    return accuracy_score(y, y_pred), f1_score(y, y_pred, average="macro")


def run_ablation(tables, base, cutoff: int | None = None) -> pd.DataFrame:
    from .features import build_features
    cutoff = config.HEADLINE_CUTOFF if cutoff is None else cutoff
    df = build_features(tables, base, cutoff)
    y = df["suitable"].to_numpy()

    rows = []
    for name, (groups, n_expected) in config.ABLATIONS.items():
        if name == "A8":
            base_cols = _features_for(["demo", "engagement", "academic", "proxies"])
            acc, f1 = _a8_alignment_oof(df, base_cols)
            n = len(base_cols) + 1
        else:
            cols = _features_for(groups)
            n = len(cols)
            assert n == n_expected, f"{name}: expected {n_expected} features, got {n}"
            pipe = make_model("Decision Tree (LEARN-RS)", cols)
            acc, f1 = _oof_acc_f1(pipe, df[cols], y)
        assert n == n_expected, f"{name}: expected {n_expected} features, got {n}"
        rows.append({"config": name, "n": n, "acc": round(acc, 3),
                     "macro_f1": round(f1, 3)})
    return pd.DataFrame(rows)
