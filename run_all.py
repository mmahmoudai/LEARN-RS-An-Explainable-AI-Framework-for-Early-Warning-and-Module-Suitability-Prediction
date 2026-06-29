#!/usr/bin/env python
"""Generate the LEARN-RS tables and figures from the OULAD data.

Usage:
    python run_all.py              # all tables + figures -> outputs/
    python run_all.py --quick      # day-40 Decision Tree tables only (fast)
    python run_all.py --section ablation cutoff
    python run_all.py --report-only   # rebuild RESULTS.md from existing tables/

Outputs (./outputs):
    tables/*.csv     one CSV per table
    figures/*.png    Figures 5-8
    RESULTS.md       all tables rendered as markdown
    results.json     machine-readable results
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from learnrs import (ablation, config, cutoff as cutoff_mod, data, evaluate,
                     fairness, interpret, stability, uncertainty)
from learnrs.features import build_features, split_X_y

TABLES_DIR = os.path.join(config.OUTPUT_DIR, "tables")
FIG_DIR = os.path.join(config.OUTPUT_DIR, "figures")

# csv filename -> section title shown in RESULTS.md (in display order)
TABLE_TITLES = {
    "dataset_summary.csv": "Table 5. OULAD dataset summary (learner-module-presentation unit)",
    "table8_importances.csv": "Table 8. Decision-Tree Gini feature importances (day-40)",
    "table9_12_model_comparison.csv": "Tables 9 & 12. Model comparison across CV schemes (day-40)",
    "table10_repeated_cv.csv": "Table 10. Repeated-CV macro-F1 (mean / SD / 95% interval)",
    "perclass_day40.csv": "Per-class performance at day 40 (Section 6.3)",
    "table13_ablation.csv": "Table 13. Ablation study A0-A8 (day-40)",
    "table14_cutoff.csv": "Table 14. Sensitivity to the feature cutoff day",
    "table15_stability.csv": "Table 15. Bootstrap rule stability (100 resamples)",
    "table17_fairness.csv": "Table 17. Subgroup fairness audit (day-40)",
}


def _save(df: pd.DataFrame, name: str) -> None:
    os.makedirs(TABLES_DIR, exist_ok=True)
    df.to_csv(os.path.join(TABLES_DIR, name), index=False)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Analyses -- each computes and saves one table, returns (csv_name, json_key, obj)
# --------------------------------------------------------------------------- #
def compute_dataset(tables, base):
    n = len(base); suit = int(base["suitable"].sum())
    df = pd.DataFrame([
        {"item": "Records (learner-module-presentation)", "value": n},
        {"item": "Suitable (Pass/Distinction)", "value": suit},
        {"item": "Not suitable (Fail/Withdrawn)", "value": n - suit},
        {"item": "Suitable rate", "value": round(suit / n, 3)},
        {"item": "Modules", "value": int(base["code_module"].nunique())},
    ])
    _save(df, "dataset_summary.csv")
    return {"records": n, "suitable": suit}


def compute_headline(tables, base):
    df = build_features(tables, base, config.HEADLINE_CUTOFF)
    X, y = split_X_y(df)
    res = evaluate.confusion_and_perclass("Decision Tree (LEARN-RS)", X, y)
    cm = res["cm"]
    perclass = pd.DataFrame([
        {"class": "not suitable", **res["not_suitable"]},
        {"class": "suitable", **res["suitable"]},
        {"class": "accuracy", "precision": res["accuracy"], "recall": res["accuracy"],
         "f1": res["accuracy"]},
        {"class": "macro avg", "precision": res["macro_f1"], "recall": res["macro_f1"],
         "f1": res["macro_f1"]},
    ]).round(3)
    _save(perclass, "perclass_day40.csv")
    _save(pd.DataFrame([{"TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
                         "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}]),
          "fig7_confusion.csv")
    return {"accuracy": res["accuracy"], "macro_f1": res["macro_f1"],
            "_cm": cm.tolist()}


def compute_importances(tables, base):
    imp = interpret.feature_importances(tables, base, config.HEADLINE_CUTOFF, top=14)
    out = imp[["rank", "label", "importance"]]
    _save(out, "table8_importances.csv")
    return {"top_feature": str(imp.iloc[0]["label"]),
            "top_importance": float(imp.iloc[0]["importance"])}


def compute_model_comparison(tables, base):
    df = build_features(tables, base, config.HEADLINE_CUTOFF)
    X, y = split_X_y(df)
    ckpt = os.path.join(TABLES_DIR, "_comparison_ckpt.csv")
    os.makedirs(TABLES_DIR, exist_ok=True)
    comp = evaluate.model_comparison(X, y, df["id_student"].to_numpy(),
                                     df["code_module"].to_numpy(), checkpoint=ckpt)
    comp = comp.round(3)
    _save(comp, "table9_12_model_comparison.csv")
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return {"model_comparison": comp.to_dict("records")}


def compute_repeated(tables, base):
    df = build_features(tables, base, config.HEADLINE_CUTOFF)
    X, y = split_X_y(df)
    scores = uncertainty.paired_fold_f1(X, y)
    summ = uncertainty.summarise(scores)
    _save(summ, "table10_repeated_cv.csv")
    nb = uncertainty.nadeau_bengio_ttest(scores["Decision Tree (LEARN-RS)"],
                                         scores["Gradient Boosting"])
    return {"repeated": summ.to_dict("records"), "nadeau_bengio": nb}


def compute_ablation(tables, base):
    ab = ablation.run_ablation(tables, base, config.HEADLINE_CUTOFF)
    _save(ab, "table13_ablation.csv")
    return {"ablation": ab.to_dict("records")}


def compute_cutoff(tables, base):
    cs = cutoff_mod.run_cutoff_sensitivity(tables, base)
    _save(cs, "table14_cutoff.csv")
    return {"cutoff": cs.to_dict("records")}


def compute_stability(tables, base):
    st = stability.bootstrap_stability(tables, base, config.HEADLINE_CUTOFF, 100)
    _save(pd.DataFrame([st]), "table15_stability.csv")
    return {"stability": st}


def compute_fairness(tables, base):
    fsum, fdet = fairness.fairness_audit(tables, base, config.HEADLINE_CUTOFF)
    _save(fsum, "table17_fairness.csv")
    _save(fdet, "appendixB_fairness_detail.csv")
    return {"fairness": fsum.to_dict("records")}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def make_figures(tables, base, results):
    os.makedirs(FIG_DIR, exist_ok=True)

    imp = interpret.feature_importances(tables, base, config.HEADLINE_CUTOFF, top=14)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp["label"][::-1], imp["importance"][::-1], color="#4477aa")
    ax.set_xlabel("Gini importance")
    ax.set_title("Decision Tree feature importance (OULAD, day-40 suitability)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig5_importance.png"), dpi=130)
    plt.close(fig)

    from sklearn.tree import plot_tree
    clf, names, _, _ = interpret.fit_display_tree(tables, base, config.HEADLINE_CUTOFF, 3)
    pretty = [interpret._pretty(n) for n in names]
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(clf, feature_names=pretty, class_names=["not suitable", "suitable"],
              filled=True, rounded=True, proportion=True, impurity=False, ax=ax, fontsize=8)
    ax.set_title("LEARN-RS Decision Tree (day-40), depth 3")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig6_tree.png"), dpi=130)
    plt.close(fig)

    if "_cm" in results:
        cm = np.array(results["_cm"])
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Not suitable", "Suitable"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Not suitable", "Suitable"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Module suitability (day-40, n={cm.sum()})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig7_confusion.png"), dpi=130)
        plt.close(fig)

    if "cutoff" in results:
        cs = pd.DataFrame(results["cutoff"])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(cs["cutoff"], cs["macro_f1"], "o-", label="Macro-F1")
        ax.plot(cs["cutoff"], cs["roc_auc"], "s--", label="ROC-AUC", color="orange")
        ax.set_ylim(0.3, 1.0); ax.set_xlabel("Feature cutoff"); ax.set_ylabel("Score")
        ax.set_title("Performance vs. data cutoff"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig8_cutoff.png"), dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# RESULTS.md
# --------------------------------------------------------------------------- #
def write_results_md():
    parts = [
        "# LEARN-RS results (OULAD)",
        "",
        "Tables and figures produced by `run_all.py` on the Open University "
        "Learning Analytics Dataset. Figures are in `outputs/figures/`.",
        "",
    ]
    for csv_name, title in TABLE_TITLES.items():
        path = os.path.join(TABLES_DIR, csv_name)
        if not os.path.exists(path):
            continue
        parts.append(f"## {title}")
        parts.append("")
        parts.append(_df_to_md(pd.read_csv(path)))
        parts.append("")
    out = os.path.join(config.OUTPUT_DIR, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"RESULTS.md written to {out}")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
ALL_SECTIONS = {
    "dataset": compute_dataset, "headline": compute_headline,
    "importances": compute_importances, "ablation": compute_ablation,
    "cutoff": compute_cutoff, "stability": compute_stability,
    "fairness": compute_fairness, "repeated": compute_repeated,
    "model_comparison": compute_model_comparison,
}
QUICK = ["dataset", "headline", "importances", "ablation", "cutoff",
         "stability", "fairness"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="day-40 Decision Tree tables only")
    ap.add_argument("--section", nargs="*", help="run only these sections")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild RESULTS.md from existing tables/ without recomputing")
    args = ap.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    if args.report_only:
        write_results_md()
        return

    names = args.section or (QUICK if args.quick else list(ALL_SECTIONS))
    print("Loading OULAD ...")
    tables, base = data.get_data()

    results = {}
    for name in names:
        print(f"  -> {name}")
        t = time.time()
        results.update(ALL_SECTIONS[name](tables, base))
        print(f"     done ({time.time()-t:.0f}s)")

    try:
        make_figures(tables, base, results)
    except Exception as e:
        print(f"     figure generation warning: {e}")

    write_results_md()
    results.pop("_cm", None)
    with open(os.path.join(config.OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print("Done.")


if __name__ == "__main__":
    main()
