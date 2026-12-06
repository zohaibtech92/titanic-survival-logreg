# Titanic Survival Prediction (Logistic Regression)

Predicting passenger survival on the Titanic with logistic regression, built step by step.

## What this project covers
- Handling missing data
- Encoding categorical variables
- Binary classification metrics: accuracy, precision, recall, confusion matrix
- Interpreting logistic regression coefficients

## Status
Steps 1-4 complete: project setup, data loaded and inspected, exploratory analysis, missing data handled.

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
