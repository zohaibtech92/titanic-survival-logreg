"""Reproduce the whole Titanic pipeline from the raw CSV:
split, clean, engineer features, encode, train, evaluate and save the model.

Run from the project root:  python src/train.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "titanic.csv"
MODEL_PATH = ROOT / "models" / "titanic_logreg.joblib"

RANDOM_STATE = 42
FEATURE_COLS = ["Age", "Fare_log", "IsFemale", "HasCabin", "Pclass", "Embarked", "FamilyGroup"]
REFERENCE_COLS = ["Pclass_1", "Embarked_S", "FamilyGroup_Alone"]


def learn_fill_values(train):
    """Fill-in values learned from the training set only (no test-set leakage)."""
    return {
        "age_lookup": train.groupby(["Sex", "Pclass"])["Age"].median().to_dict(),
        "embarked_mode": train["Embarked"].mode()[0],
    }


def clean(data, fill):
    """Step 4: handle missing values."""
    data = data.copy()
    data["HasCabin"] = data["Cabin"].notna().astype(int)
    data = data.drop(columns="Cabin")
    data["Embarked"] = data["Embarked"].fillna(fill["embarked_mode"])
    group_median = data.apply(lambda row: fill["age_lookup"][(row["Sex"], row["Pclass"])], axis=1)
    data["Age"] = data["Age"].fillna(group_median)
    return data


def add_features(data):
    """Step 5: engineer new features."""
    data = data.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["FamilyGroup"] = pd.cut(
        data["FamilySize"], bins=[0, 1, 4, 100], labels=["Alone", "Small", "Large"]
    )
    data["Fare_log"] = np.log1p(data["Fare"])
    data["IsFemale"] = (data["Sex"] == "female").astype(int)
    return data


def encode(data):
    """Step 5: one-hot encode the categorical columns."""
    X = data[FEATURE_COLS].copy()
    return pd.get_dummies(X, columns=["Pclass", "Embarked", "FamilyGroup"], dtype=int)


def build_pipeline():
    """Step 6: scale Age and Fare_log, pass the 0/1 columns through, then logistic regression."""
    preprocess = ColumnTransformer(
        [("scale", StandardScaler(), ["Age", "Fare_log"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prep", preprocess),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def main():
    df = pd.read_csv(RAW_PATH)
    train, test = train_test_split(
        df, test_size=0.2, stratify=df["Survived"], random_state=RANDOM_STATE
    )

    fill = learn_fill_values(train)
    train_fe = add_features(clean(train, fill))
    test_fe = add_features(clean(test, fill))

    X_train = encode(train_fe).drop(columns=REFERENCE_COLS)
    X_test = encode(test_fe).reindex(columns=X_train.columns, fill_value=0)
    y_train, y_test = train_fe["Survived"], test_fe["Survived"]

    pipe = build_pipeline().fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    print(f"Train / test size : {len(X_train)} / {len(X_test)}")
    print(f"Train accuracy    : {pipe.score(X_train, y_train):.3f}")
    print(f"Test accuracy     : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Test precision    : {precision_score(y_test, y_pred):.3f}")
    print(f"Test recall       : {recall_score(y_test, y_pred):.3f}")
    print(f"Test F1           : {f1_score(y_test, y_pred):.3f}")
    print(f"Test ROC-AUC      : {roc_auc_score(y_test, y_proba):.3f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
