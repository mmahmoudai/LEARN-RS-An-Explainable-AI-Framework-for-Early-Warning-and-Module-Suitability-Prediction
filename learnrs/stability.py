"""Decision-rule stability via bootstrap resampling (Table 15, Section 6.8).

100 bootstrap resamples of the day-40 data are each fit with the tuned tree;
we track the root-split feature, the out-of-bag macro-F1, and the tree depth.
A root that recurs in 100/100 resamples shows the headline rule is a robust
property of the data, not an artefact of one sample.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import config
from .features import build_features, split_X_y
from .models import make_model


def _root_feature_name(pipe) -> str:
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    return names[clf.tree_.feature[0]]


def bootstrap_stability(tables, base, cutoff: int = 40, n_boot: int = 100) -> dict:
    from sklearn.metrics import f1_score

    df = build_features(tables, base, cutoff)
    X, y = split_X_y(df)
    cols = list(X.columns)
    n = len(X)
    rng = np.random.default_rng(config.SEED)

    roots, oob_f1, depths = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        oob = np.setdiff1d(np.arange(n), np.unique(idx))
        pipe = make_model("Decision Tree (LEARN-RS)", cols)
        pipe.fit(X.iloc[idx], y[idx])
        roots.append(_root_feature_name(pipe))
        depths.append(pipe.named_steps["clf"].get_depth())
        if len(oob):
            oob_f1.append(f1_score(y[oob], pipe.predict(X.iloc[oob]), average="macro"))

    root, freq = Counter(roots).most_common(1)[0]
    return {
        "most_common_root": root,
        "root_frequency": f"{freq}/{n_boot}",
        "oob_macro_f1_mean": float(np.mean(oob_f1)),
        "oob_macro_f1_sd": float(np.std(oob_f1, ddof=1)),
        "avg_tree_depth": float(np.mean(depths)),
    }
