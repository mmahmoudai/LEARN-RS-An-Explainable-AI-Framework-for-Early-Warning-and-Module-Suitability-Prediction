# LEARN-RS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21041321.svg)](https://doi.org/10.5281/zenodo.21041321)

Code for the paper:

> **LEARN-RS: An Explainable AI Framework for Early-Warning and
> Module-Suitability Prediction in LMS-Based Personalised Learning**
> AbdelMoniem Helmy, Mohammed Farsi, Muhammad Mahmoud — *Information* (MDPI), 2026.

LEARN-RS builds leakage-safe learner profiles from the Open University Learning
Analytics Dataset (OULAD) — demographics, virtual-learning-environment activity,
assessment performance, and Kolb-inspired behavioural proxies — and trains an
interpretable Decision Tree to predict module suitability and surface
early-warning signals at a configurable cutoff day.

## Installation

Python 3.10+.

```bash
pip install -r requirements.txt
```

## Data

OULAD is © The Open University, released under CC BY 4.0
(https://analyse.kmi.open.ac.uk/open_dataset, DOI 10.1038/sdata.2017.171). It is
not redistributed here. Download and extract it into `data/oulad/`:

```bash
python scripts/download_data.py
```

## Running

```bash
python run_all.py            # generate all tables and figures into outputs/
python run_all.py --quick    # day-40 Decision Tree tables only
python run_all.py --section ablation cutoff fairness
```

Outputs are written to `outputs/`:

- `tables/*.csv` — feature importances, model comparison, ablation, cutoff
  sensitivity, bootstrap stability, and the subgroup fairness audit.
- `figures/*.png` — feature importance, the depth-3 decision tree, the day-40
  confusion matrix, and the cutoff-sensitivity curve.
- `RESULTS.md` — all tables rendered together; `results.json` — machine-readable.

## Package layout

```
learnrs/
  config.py       seed, cutoffs, Kolb activity-type grouping, feature groups, model grid
  data.py         OULAD loading, modelling index, target construction
  features.py     cutoff-aware leakage-safe feature engineering
  preprocess.py   train-only one-hot / median-impute / standardise pipeline
  models.py       the eight classifiers and the Decision-Tree grid search
  evaluate.py     cross-validation schemes, metrics, confusion matrix
  ablation.py     feature-group ablation, including the behavioural-alignment feature
  cutoff.py       feature-cutoff sensitivity
  stability.py    bootstrap rule stability
  fairness.py     subgroup fairness audit
  uncertainty.py  repeated cross-validation and the Nadeau-Bengio paired t-test
  interpret.py    feature importances, decision rules, and the display tree
  service.py      stateless suitability-service reference implementation
run_all.py        generate every table and figure
scripts/          download_data.py
```

## Citation

The archived software release is on Zenodo: **https://doi.org/10.5281/zenodo.21041321**

To cite the paper:

```bibtex
@article{helmy2026learnrs,
  title   = {LEARN-RS: An Explainable AI Framework for Early-Warning and
             Module-Suitability Prediction in LMS-Based Personalised Learning},
  author  = {Helmy, AbdelMoniem and Farsi, Mohammed and Mahmoud, Muhammad},
  journal = {Information},
  year    = {2026},
  publisher = {MDPI}
}
```
