# Titanic Survival Prediction (Logistic Regression)

Predicting passenger survival on the Titanic with logistic regression, built step by step.

## What this project covers
- Handling missing data
- Encoding categorical variables
- Binary classification metrics: accuracy, precision, recall, confusion matrix
- Interpreting logistic regression coefficients

## Status
Steps 1-9 complete: project setup, data loaded and inspected, exploratory analysis, missing data handled, features engineered and encoded, first model trained, model evaluated, coefficients interpreted, model validated.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Titanic passenger dataset (891 passengers, 12 columns) from the DataScienceDojo datasets repo, saved at `data/raw/titanic.csv`.

| Column | Meaning |
|---|---|
| Survived | Target: 0 = died, 1 = survived |
| Pclass | Ticket class: 1 = upper, 2 = middle, 3 = lower |
| Name, Sex, Age | Passenger details |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Ticket, Fare, Cabin | Ticket number, fare paid, cabin number |
| Embarked | Port: C = Cherbourg, Q = Queenstown, S = Southampton |

## First look (Step 2)
- 891 rows, 12 columns, no duplicate rows
- Missing values: Cabin (77.1%), Age (19.9%), Embarked (0.2%)
- 38.4% of passengers survived, so the classes are moderately imbalanced

## Exploratory analysis (Step 3)
![EDA overview](reports/figures/eda_overview.png)

- Sex is the strongest signal: 74.2% of women survived vs 18.9% of men
- Class matters: survival was 63.0% in 1st class, 47.3% in 2nd, 24.2% in 3rd
- Sex and class interact: 96.8% of 1st-class women survived vs 13.5% of 3rd-class men
- Children (0-12) survived at 58.0%, seniors (61+) at 22.7% (small group of 22)
- Family size is non-linear: small families (2-4) did best, singles and large families did worse
- Port of embarkation differences largely reflect class mix (Cherbourg was about half 1st class, Queenstown 93.5% 3rd class)

## Missing data and train/test split (Step 4)
Data is split first (80/20, stratified on `Survived`, `random_state=42`: 712 train / 179 test) so that fill-in values are learned from the training set only and nothing leaks from the test set.

| Column | Missing | Treatment |
|---|---|---|
| Age | 19.9% | Filled with the training-set median for the passenger's Sex and Pclass |
| Cabin | 77.1% | Replaced by a `HasCabin` flag (1 = cabin recorded), original column dropped |
| Embarked | 0.2% (2 rows) | Filled with the most common port in the training set (S) |

Cleaned data is saved to `data/processed/train_clean.csv` and `data/processed/test_clean.csv`.

## Feature engineering and encoding (Step 5)
Final feature set (10 numeric columns) saved as `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` in `data/processed/`.

| Feature | How it was built |
|---|---|
| Age | Cleaned age from Step 4 |
| Fare_log | `log(1 + Fare)`, which reduces skew from 4.65 to 0.31 |
| IsFemale | 1 if Sex is female, else 0 |
| HasCabin | 1 if a cabin was recorded, else 0 |
| Pclass_2, Pclass_3 | One-hot encoding, 1st class is the reference |
| Embarked_C, Embarked_Q | One-hot encoding, Southampton (S) is the reference |
| FamilyGroup_Small, FamilyGroup_Large | Family size 2-4 and 5+, travelling alone is the reference |

Survival by family group (train): alone 30.0%, small 59.2%, large 16.0%.
Column order of the test set is aligned to the training set. Scaling is done inside the model pipeline in Step 6.

## Baseline and first model (Step 6)
- Baseline (always predict "died"): 61.5% test accuracy
- Logistic regression: 81.6% train / 81.0% test accuracy
- Pipeline: `StandardScaler` on Age and Fare_log, binary columns passed through unchanged, then `LogisticRegression(max_iter=1000)`
- Trained pipeline saved to `models/titanic_logreg.joblib`

Accuracy is only a first look. Precision, recall and the confusion matrix are covered in the next step.

## Evaluation (Step 7)
Results on the held-out test set (179 passengers, 69 survivors):

![Confusion matrix](reports/figures/confusion_matrix.png)

| Metric | Logistic regression | Baseline (always "died") |
|---|---|---|
| Accuracy | 0.810 | 0.615 |
| Precision (survived) | 0.769 | 0.000 |
| Recall (survived) | 0.725 | 0.000 |
| F1 (survived) | 0.746 | 0.000 |

- The model correctly identified 50 of 69 survivors and 95 of 110 non-survivors
- It made 15 false alarms (predicted survived, actually died) and 19 misses (predicted died, actually survived)
- The test set is small, so one passenger moves recall by about 1.4 points; these numbers are estimates, not exact truths

## Interpretation (Step 8)
![Odds ratios](reports/figures/odds_ratios.png)

Odds ratios from the trained model, other features held constant (95% interval from 300 bootstrap resamples of the training set):

| Feature | Odds ratio | 95% interval |
|---|---|---|
| Female (vs male) | 11.49 | 8.04 - 18.10 |
| Has a cabin record | 2.74 | 1.55 - 4.91 |
| Fare, per doubling | 1.31 | 1.06 - 1.63 |
| Age, per +10 years | 0.69 | 0.60 - 0.83 |
| 3rd class (vs 1st) | 0.39 | 0.18 - 0.77 |
| Family of 5+ (vs alone) | 0.17 | 0.07 - 0.35 |
| 2nd class (vs 1st) | 0.94 | 0.52 - 1.61 |
| Family of 2-4 (vs alone) | 1.01 | 0.64 - 1.59 |
| Embarked at Queenstown (vs Southampton) | 1.78 | 0.88 - 3.20 |
| Embarked at Cherbourg (vs Southampton) | 1.32 | 0.81 - 2.21 |

- Sex, age, 3rd class, large family, fare and cabin record show clear effects (interval does not include 1)
- 2nd class, small family and port of embarkation show no clear effect once the other features are accounted for
- Example: a male passenger of average age and fare in 1st class, alone, from Southampton, with no cabin record has a predicted survival probability of 23.4%; the same passenger as a woman, 77.8%
- These are associations in one historical dataset, not causal effects

## Validation, threshold and Title experiment (Step 9)
![ROC curve and threshold trade-off](reports/figures/roc_and_threshold.png)

5-fold stratified cross-validation on the training set (mean ± std across folds):

| Metric | Score |
|---|---|
| Accuracy | 0.815 ± 0.019 |
| Precision | 0.781 ± 0.053 |
| Recall | 0.725 ± 0.050 |
| F1 | 0.750 ± 0.022 |
| ROC-AUC | 0.871 ± 0.023 |

- Test-set ROC-AUC is 0.841, near the low end of the fold range (0.839 - 0.891); the test set is small (179 passengers)
- Threshold: the cross-validated F1 is almost flat between 0.30 and 0.50. Using 0.43 (best on training data) instead of 0.50 moves the test result from precision 0.769 / recall 0.725 to precision 0.743 / recall 0.754 with no real change in F1 (0.748 vs 0.746), so the default 0.50 is kept
- Title experiment (Mr / Mrs / Miss / Master / Rare from the Name column), compared in cross-validation on the training set only: accuracy 0.815 to 0.827 and ROC-AUC 0.871 to 0.879. This is a small gain, inside the fold-to-fold spread, and Title mostly repeats Sex, so the 10-feature model is kept for easier interpretation
