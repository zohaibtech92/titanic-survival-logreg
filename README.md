# Titanic Survival Prediction (Logistic Regression)

Predicting passenger survival on the Titanic with logistic regression, built step by step.

## What this project covers
- Handling missing data
- Encoding categorical variables
- Binary classification metrics: accuracy, precision, recall, confusion matrix
- Interpreting logistic regression coefficients

## Status
Steps 1-7 complete: project setup, data loaded and inspected, exploratory analysis, missing data handled, features engineered and encoded, first model trained, model evaluated.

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
