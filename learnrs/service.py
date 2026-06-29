"""Conceptual LEARN-RS suitability service (Section 8.3, Table 18).

A stateless reference implementation of the deployment API: given a learner's
cutoff-aware features it returns a module-suitability label, a calibrated
leaf-probability confidence, an at-risk early-warning flag, and a plain-language
rule rationale.  Low-confidence predictions are flagged for instructor review
(reject-and-refer, Section 8.8).  The service exposes only the prediction and
its rationale, never raw demographic attributes (Section 8.3).

This implements the deployment design of Section 8.3 as a working demonstrator
on real features; it is not a production LMS plugin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .features import build_features, split_X_y
from .interpret import _pretty, _raw_preprocessor
from .models import make_model
from sklearn.tree import DecisionTreeClassifier

LOW_CONFIDENCE = 0.60  # leaf prob below this -> route to instructor (Section 6.9)


@dataclass
class LearnRSService:
    cutoff: int
    feature_cols: list
    _pipe: object = field(repr=False, default=None)        # tuned model (predict)
    _disp_clf: object = field(repr=False, default=None)    # raw display tree (explain)
    _disp_prep: object = field(repr=False, default=None)
    _disp_names: list = field(repr=False, default=None)

    @classmethod
    def from_data(cls, tables, base, cutoff: int = 40, display_depth: int = 4):
        df = build_features(tables, base, cutoff)
        X, y = split_X_y(df)
        pipe = make_model("Decision Tree (LEARN-RS)", list(X.columns))
        pipe.fit(X, y)

        prep = _raw_preprocessor(list(X.columns))
        Xt = prep.fit_transform(X)
        disp = DecisionTreeClassifier(criterion="gini", max_depth=display_depth,
                                      min_samples_leaf=50, random_state=config.SEED)
        disp.fit(Xt, y)
        return cls(cutoff=cutoff, feature_cols=list(X.columns), _pipe=pipe,
                   _disp_clf=disp, _disp_prep=prep,
                   _disp_names=list(prep.get_feature_names_out()))

    # --------------------------------------------------------------------- #
    def _explain(self, row_df: pd.DataFrame) -> list[str]:
        """Plain-English conditions along the display-tree decision path."""
        xt = self._disp_prep.transform(row_df)
        path = self._disp_clf.decision_path(xt).indices
        tree = self._disp_clf.tree_
        out = []
        for node in path:
            f = tree.feature[node]
            if f < 0:  # leaf
                continue
            name = _pretty(self._disp_names[f])
            thr = tree.threshold[node]
            val = float(xt[0, f])
            rel = "at or below" if val <= thr else "above"
            out.append(f"{name} is {rel} {thr:.1f} (value {val:.1f})")
        return out

    def predict(self, features: dict) -> dict:
        """Score one learner.  ``features`` maps raw feature names to values
        (missing ones default to NaN / 0 as in the pipeline)."""
        row = {c: features.get(c, np.nan) for c in self.feature_cols}
        row_df = pd.DataFrame([row])

        proba = self._pipe.predict_proba(row_df)[0]
        pred = int(self._pipe.predict(row_df)[0])
        confidence = float(proba[pred])
        suitable = bool(pred == 1)

        conditions = self._explain(row_df)
        if suitable:
            signal = "Associated with suitable (likely on track)"
            action = "Maintain pace; offer enrichment or stretch material"
        else:
            signal = "Associated with not-suitable (early-warning)"
            action = "Proactive outreach / re-engagement nudge or formative support"
        refer = confidence < LOW_CONFIDENCE

        return {
            "suitability": "suitable" if suitable else "not_suitable",
            "at_risk": not suitable,
            "confidence": round(confidence, 3),
            "predicted_signal": signal,
            "explanation": "; ".join(conditions) or "root prediction",
            "suggested_action": action,
            "route_to_instructor": refer,
            "cutoff_day": self.cutoff,
        }


def demo(tables, base, n: int = 5, cutoff: int = 40) -> pd.DataFrame:
    """Score a few real learners to demonstrate the API output."""
    svc = LearnRSService.from_data(tables, base, cutoff)
    df = build_features(tables, base, cutoff)
    X, _ = split_X_y(df)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(X), size=n, replace=False)
    rows = []
    for i in idx:
        feats = X.iloc[i].to_dict()
        r = svc.predict(feats)
        r["learner_row"] = int(i)
        rows.append(r)
    return pd.DataFrame(rows)
