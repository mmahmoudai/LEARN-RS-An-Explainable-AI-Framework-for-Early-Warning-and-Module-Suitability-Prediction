"""The eight classifiers of Table 11, each as a (preprocessor + clf) pipeline.

The Decision Tree is the interpretable LEARN-RS model and is tuned by grid
search (Section 5.7); the other seven use the fixed settings of Table 11.  All
share the same preprocessing and random seed 42.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocess import make_preprocessor

# Display order used in every comparison table.
MODEL_ORDER = [
    "Majority Class", "Logistic Regression", "Gaussian NB",
    "Decision Tree (LEARN-RS)", "Random Forest", "Gradient Boosting",
    "SVM (RBF)", "MLP",
]


def _classifier(name: str, dt_params: dict | None = None):
    """Return a fresh classifier instance for ``name`` (no preprocessing)."""
    if name == "Majority Class":
        return DummyClassifier(strategy="most_frequent")
    if name == "Logistic Regression":
        return LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                  max_iter=5000, random_state=config.SEED)
    if name == "Gaussian NB":
        return GaussianNB()
    if name == "Decision Tree (LEARN-RS)":
        params = dict(criterion="gini", max_depth=8, min_samples_leaf=50)
        if dt_params:
            params.update({k.replace("clf__", ""): v for k, v in dt_params.items()})
        return DecisionTreeClassifier(random_state=config.SEED, **params)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=config.SEED,
                                      n_jobs=-1)
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                          max_depth=3, random_state=config.SEED)
    if name == "SVM (RBF)":
        # no probability=True (slow); ROC-AUC uses decision_function instead
        return SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=1000,
                   random_state=config.SEED)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                             solver="adam", max_iter=300, random_state=config.SEED)
    raise ValueError(f"unknown model {name!r}")


def make_model(name: str, feature_cols: list[str], dt_params: dict | None = None) -> Pipeline:
    """Full pipeline: shared preprocessor + the named classifier."""
    return Pipeline([
        ("prep", make_preprocessor(feature_cols)),
        ("clf", _classifier(name, dt_params)),
    ])


def tune_decision_tree(X, y, feature_cols: list[str], n_splits: int = 5,
                       verbose: int = 0):
    """Grid-search the Decision Tree over criterion / depth / min-leaf / class
    weight, scoring macro-F1 with stratified k-fold (Table 11).  Returns the
    fitted GridSearchCV; at the day-40 cutoff the selected configuration is
    gini, max depth 8, min 50 samples per leaf (Section 5.7).
    """
    pipe = Pipeline([
        ("prep", make_preprocessor(feature_cols)),
        ("clf", DecisionTreeClassifier(random_state=config.SEED)),
    ])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    gs = GridSearchCV(pipe, config.DT_GRID, scoring="f1_macro", cv=cv,
                      n_jobs=-1, verbose=verbose)
    gs.fit(X, y)
    return gs
