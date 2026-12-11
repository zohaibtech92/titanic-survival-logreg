# Titanic Survival Prediction (Logistic Regression)

Would you have survived the Titanic? This project predicts passenger survival with logistic regression, built step by step from raw data to a validated, interpreted model. It covers missing data, categorical encoding, and the metrics that matter for classification: accuracy, precision, recall, the confusion matrix, and ROC-AUC.

## Results
Evaluated on a held-out test set of 179 passengers (69 survivors):

| Metric | Logistic regression | Baseline (always predicts "died") |
|---|---|---|
| Accuracy | 0.810 | 0.615 |
| Precision (survived) | 0.769 | 0.000 |
| Recall (survived) | 0.725 | 0.000 |
| F1 (survived) | 0.746 | 0.000 |
| ROC-AUC | 0.841 | - |

5-fold cross-validation on the training set: accuracy 0.815 ± 0.019, ROC-AUC 0.871 ± 0.023.

![Confusion matrix](reports/figures/confusion_matrix.png)

## Key findings
Odds ratios from the model, other features held constant (95% intervals from 300 bootstrap resamples of the training set):

- Women had about 11.5 times the odds of survival of men (8.04 - 18.10)
- 3rd class had about 0.39 times the odds of 1st class (0.18 - 0.77); 2nd class showed no clear difference from 1st (0.94, 0.52 - 1.61)
- Each additional 10 years of age multiplied the odds by 0.69 (0.60 - 0.83)
- Families of 5 or more had 0.17 times the odds of people travelling alone (0.07 - 0.35)
- Small families (2-4) survived more often in the raw data (59.2% vs 30.0%) but showed no clear advantage once sex, class and age were accounted for (1.01, 0.64 - 1.59)
- Having a cabin record was associated with 2.74 times the odds (1.55 - 4.91)

![Odds ratios](reports/figures/odds_ratios.png)

## Method
1. **Split first.** 80/20 stratified train/test split (`random_state=42`) before any cleaning, so nothing is learned from the test set.
2. **Missing data.** Age: median of the passenger's sex and class group. Cabin (77% missing): replaced by a `HasCabin` flag. Embarked (2 rows): most common port. All fill-in values come from the training set only.
3. **Features.** `IsFemale`, `Age`, `Fare_log` (log-transformed fare), `HasCabin`, and one-hot encoded `Pclass`, `Embarked` and `FamilyGroup` (alone / 2-4 / 5+), with one reference category dropped from each group.
4. **Model.** A scikit-learn pipeline: `StandardScaler` on Age and Fare_log, then `LogisticRegression`.
5. **Validation.** Stratified 5-fold cross-validation, ROC-AUC, threshold analysis, and a `Title` feature experiment (small gain, not adopted: it mostly repeats Sex and makes coefficients harder to read).

![EDA overview](reports/figures/eda_overview.png)
![ROC curve and threshold trade-off](reports/figures/roc_and_threshold.png)

## Notebooks
| Notebook | Topic |
|---|---|
| `01_data_overview` | Load the data, shape, types, missing values, target balance |
| `02_eda` | Survival by sex, class, age, family size and port |
| `03_missing_data` | Train/test split and missing-data handling |
| `04_feature_engineering` | New features and categorical encoding |
| `05_model_training` | Baseline, pipeline, logistic regression |
| `06_evaluation` | Confusion matrix, precision, recall, F1 |
| `07_interpretation` | Coefficients, odds ratios, bootstrap intervals |
| `08_validation_and_threshold` | Cross-validation, ROC-AUC, threshold, Title experiment |

## Project structure
```
titanic-survival-logreg/
├── data/
│   ├── raw/                 original Titanic CSV (891 passengers)
│   └── processed/           cleaned data, features and targets
├── models/                  trained pipeline (joblib)
├── notebooks/               step-by-step analysis (01-08)
├── reports/figures/         charts used in this README
├── src/train.py             reproduces the full pipeline from raw data
├── requirements.txt
└── README.md
```

## Reproduce
```bash
git clone https://github.com/zohaibtech92/titanic-survival-logreg.git
cd titanic-survival-logreg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

## Limitations
- Small dataset: the test set has only 179 passengers, so test metrics are noisy estimates (one passenger moves recall by about 1.4 points)
- The findings are associations in one historical dataset, not causal effects
- Fill-in values for Age and Embarked were learned on the whole training set before cross-validation, so the cross-validation scores are not perfectly leak-free
- Regularization strength was left at the scikit-learn default and not tuned

## Possible next steps
- Tune the regularization strength with cross-validation
- Adopt the `Title` feature as a v2 model and compare it on the test set once
- Compare with tree-based models such as random forest or gradient boosting

## Data
Titanic passenger data (891 rows), copied from the DataScienceDojo datasets repository.
