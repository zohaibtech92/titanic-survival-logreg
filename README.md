# Titanic Survival Prediction (Logistic Regression)

Predicting passenger survival on the Titanic with logistic regression, built step by step.

## What this project covers
- Handling missing data
- Encoding categorical variables
- Binary classification metrics: accuracy, precision, recall, confusion matrix
- Interpreting logistic regression coefficients

## Status
Steps 1-2 complete: project setup, data loaded and inspected.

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
