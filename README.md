# Home Credit Default Risk

CS4048 Data Science project by Khuzaima Aslam (23F-0520) and M. Saad (23F-0526), FAST NUCES.

## Summary

Binary classification of `TARGET` (1 = payment difficulties, 0 = repaid) on `application_train.csv`, without data leakage. The data is split 70/15/15 first. All preprocessing is fitted on training rows (again inside every cross-validation fold), and only the rows used to fit a model are undersampled (defaulters : non-defaulters = 1:1). ROC-AUC is the primary metric.

## Setup

Python 3.11 is used. On Windows, from the project folder:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

1. Download the Home Credit files from the course page on Google Classroom (GCR).
2. Create the folder `data/raw/` and put these three files in it:
   - `application_train.csv`
   - `application_test.csv`
   - `HomeCredit_columns_description.csv`

The `data/` folder is not committed. The cleaned files and split IDs are written to `data/clean/` by the first notebook.

## Run order

Run the notebooks in this order, in VS Code (Run All) or from the project folder:

```
python -m nbconvert --to notebook --execute --inplace notebooks/01_cleaning_eda.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_features_imbalance.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_models_evaluation.ipynb
```

All three together take about 5 minutes on a laptop.

## Folder layout

| Path | Content |
|---|---|
| `notebooks/` | cleaning and EDA, features and imbalance, models and evaluation |
| `src/` | `cleaning.py`, `features.py`, `evaluate.py` |
| `reports/figures/` | charts |
| `reports/tables/` | CSV file of every reported number |
| `reports/Home_Credit_Report.pdf` | final report |
| `slides/` | presentation |

## Final leaderboard

Test set of 46,127 applicants. Precision, recall and F1 are for `TARGET` = 1. Tuned thresholds come from the validation set.

| Model Name | ROC-AUC CV mean ± std | ROC-AUC test | Precision 0.50 | Recall 0.50 | F1 0.50 | Precision tuned | Recall tuned | F1 tuned | Log-Loss | Brier Score |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic unpenalized (C=inf, undersampled 1:1) | 0.7480 ± 0.0063 | 0.7506 | 0.1627 | 0.6877 | 0.2631 | 0.2339 | 0.3886 | 0.2920 | 0.5935 | 0.2033 |
| Logistic L2 (C=0.01, undersampled 1:1) | 0.7483 ± 0.0062 | 0.7508 | 0.1626 | 0.6877 | 0.2630 | 0.2332 | 0.3861 | 0.2908 | 0.5931 | 0.2032 |
| Logistic L1 (C=0.1, undersampled 1:1) | 0.7483 ± 0.0062 | 0.7508 | 0.1621 | 0.6874 | 0.2624 | 0.2356 | 0.3789 | 0.2905 | 0.5936 | 0.2034 |
| Decision tree (max_depth=5, undersampled 1:1) | 0.7184 ± 0.0057 | 0.7264 | 0.1517 | 0.6617 | 0.2468 | 0.2112 | 0.4052 | 0.2776 | 0.6144 | 0.2123 |
| Random forest (n_estimators=300, max_leaf_nodes=1024, undersampled 1:1) | 0.7492 ± 0.0062 | 0.7534 | 0.1623 | 0.6890 | 0.2628 | 0.2457 | 0.3872 | 0.3006 | 0.5952 | 0.2038 |

The random forest is highest by cross-validation, but its lead over logistic L2 (0.0009) is inside one standard deviation. The models rank applicants well, but their probabilities are not calibrated because they are fitted on balanced data.
