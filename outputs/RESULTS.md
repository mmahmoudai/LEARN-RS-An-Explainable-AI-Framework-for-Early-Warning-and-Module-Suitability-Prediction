# LEARN-RS results (OULAD)

Tables and figures produced by `run_all.py` on the Open University Learning Analytics Dataset. Figures are in `outputs/figures/`.

## Table 5. OULAD dataset summary (learner-module-presentation unit)

| item | value |
|---|---|
| Records (learner-module-presentation) | 32593.000 |
| Suitable (Pass/Distinction) | 15385.000 |
| Not suitable (Fail/Withdrawn) | 17208.000 |
| Suitable rate | 0.472 |
| Modules | 7.000 |

## Table 8. Decision-Tree Gini feature importances (day-40)

| rank | label | importance |
|---|---|---|
| 1 | Last click day (engagement recency) | 0.544 |
| 2 | Weighted assessment score | 0.162 |
| 3 | Module GGG | 0.053 |
| 4 | Mean assessment score | 0.047 |
| 5 | Assessment-present indicator | 0.036 |
| 6 | Assessments submitted (count) | 0.025 |
| 7 | Study-habit consistency | 0.024 |
| 8 | Module BBB | 0.017 |
| 9 | Highest education: Lower Than A Level | 0.016 |
| 10 | On-time submission rate | 0.010 |
| 11 | Active days | 0.010 |
| 12 | Module FFF | 0.008 |
| 13 | Module AAA | 0.007 |
| 14 | total clicks | 0.004 |

## Tables 9 & 12. Model comparison across CV schemes (day-40)

| Model | strat_acc | strat_f1 | strat_auc | learner_f1 | module_f1 | module_auc |
|---|---|---|---|---|---|---|
| Majority Class | 0.528 | 0.346 | 0.500 | 0.346 | 0.323 | 0.500 |
| Logistic Regression | 0.777 | 0.777 | 0.861 | 0.777 | 0.681 | 0.823 |
| Gaussian NB | 0.718 | 0.716 | 0.796 | 0.716 | 0.652 | 0.786 |
| Decision Tree (LEARN-RS) | 0.758 | 0.758 | 0.840 | 0.756 | 0.668 | 0.788 |
| Random Forest | 0.773 | 0.773 | 0.857 | 0.774 | 0.675 | 0.816 |
| Gradient Boosting | 0.776 | 0.776 | 0.862 | 0.775 | 0.679 | 0.820 |
| SVM (RBF) | 0.778 | 0.778 | 0.857 | 0.778 | 0.684 | 0.801 |
| MLP | 0.717 | 0.716 | 0.802 | 0.720 | 0.635 | 0.734 |

## Table 10. Repeated-CV macro-F1 (mean / SD / 95% interval)

| Model | mean | sd | ci_low | ci_high |
|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.004 | 0.770 | 0.785 |
| Decision Tree (LEARN-RS) | 0.759 | 0.007 | 0.745 | 0.772 |
| Random Forest | 0.773 | 0.005 | 0.763 | 0.783 |
| Gradient Boosting | 0.776 | 0.005 | 0.767 | 0.785 |

## Per-class performance at day 40 (Section 6.3)

| class | precision | recall | f1 |
|---|---|---|---|
| not suitable | 0.815 | 0.702 | 0.754 |
| suitable | 0.712 | 0.821 | 0.762 |
| accuracy | 0.758 | 0.758 | 0.758 |
| macro avg | 0.758 | 0.758 | 0.758 |

## Table 13. Ablation study A0-A8 (day-40)

| config | n | acc | macro_f1 |
|---|---|---|---|
| A0 | 11 | 0.610 | 0.608 |
| A1 | 4 | 0.681 | 0.680 |
| A2 | 10 | 0.703 | 0.703 |
| A3 | 8 | 0.726 | 0.726 |
| A4 | 21 | 0.729 | 0.729 |
| A5 | 19 | 0.747 | 0.747 |
| A6 | 14 | 0.707 | 0.706 |
| A7a | 29 | 0.758 | 0.758 |
| A7 | 33 | 0.758 | 0.758 |
| A8 | 34 | 0.759 | 0.759 |

## Table 14. Sensitivity to the feature cutoff day

| cutoff | acc | macro_f1 | roc_auc |
|---|---|---|---|
| day20 | 0.713 | 0.713 | 0.791 |
| day40 | 0.758 | 0.758 | 0.840 |
| day60 | 0.795 | 0.794 | 0.872 |
| full | 0.941 | 0.941 | 0.979 |

## Table 15. Bootstrap rule stability (100 resamples)

| most_common_root | root_frequency | oob_macro_f1_mean | oob_macro_f1_sd | avg_tree_depth |
|---|---|---|---|---|
| last_click_day | 100/100 | 0.751 | 0.005 | 8.000 |

## Table 17. Subgroup fairness audit (day-40)

| Attribute | Groups | acc_gap | macro_f1_gap | parity_gap | eq_opp_gap |
|---|---|---|---|---|---|
| Gender | 2 | 0.026 | 0.027 | 0.042 | 0.001 |
| Disability | 2 | 0.026 | 0.030 | 0.064 | 0.032 |
| Age band | 3 | 0.045 | 0.024 | 0.174 | 0.096 |
| IMD band | 10 | 0.037 | 0.036 | 0.190 | 0.089 |
| Highest education | 5 | 0.020 | 0.049 | 0.313 | 0.105 |
| Region | 13 | 0.041 | 0.049 | 0.152 | 0.082 |
