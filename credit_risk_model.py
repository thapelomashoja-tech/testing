"""Example ML model for finance: predict loan default risk from borrower features.

Trains a logistic regression classifier on synthetic loan application data
(income, debt-to-income ratio, credit score, loan amount) and reports the
standard classification metrics used to judge credit risk models.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    roc_auc: float


def make_loan_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic loan applications with a plausible default pattern."""
    rng = np.random.default_rng(seed)

    credit_score = rng.normal(650, 80, n_samples).clip(300, 850)
    annual_income = rng.lognormal(mean=10.8, sigma=0.4, size=n_samples)
    debt_to_income = rng.beta(2, 5, n_samples)
    loan_amount = rng.lognormal(mean=9.5, sigma=0.5, size=n_samples)

    # Higher default risk with low credit score, high DTI, and large loans
    # relative to income; noise keeps it a genuine estimation problem.
    risk_score = (
        -0.02 * (credit_score - 650)
        + 6.0 * debt_to_income
        + 1.5 * (loan_amount / annual_income)
        + rng.normal(0, 1.0, n_samples)
    )
    default_probability = 1 / (1 + np.exp(-(risk_score - 2.0)))
    defaulted = rng.binomial(1, default_probability)

    return pd.DataFrame(
        {
            "credit_score": credit_score,
            "annual_income": annual_income,
            "debt_to_income": debt_to_income,
            "loan_amount": loan_amount,
            "defaulted": defaulted,
        }
    )


def train_model(df: pd.DataFrame) -> tuple[LogisticRegression, StandardScaler, Metrics]:
    features = ["credit_score", "annual_income", "debt_to_income", "loan_amount"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["defaulted"], test_size=0.25, random_state=42, stratify=df["defaulted"]
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    metrics = Metrics(
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions),
        recall=recall_score(y_test, predictions),
        roc_auc=roc_auc_score(y_test, probabilities),
    )
    return model, scaler, metrics


def format_report(model: LogisticRegression, features: list[str], metrics: Metrics) -> str:
    coefficients = "\n".join(
        f"  {name:<15} {coef:+.3f}" for name, coef in zip(features, model.coef_[0])
    )
    return (
        "Loan default risk model\n"
        "------------------------\n"
        f"accuracy:  {metrics.accuracy:.3f}\n"
        f"precision: {metrics.precision:.3f}\n"
        f"recall:    {metrics.recall:.3f}\n"
        f"roc_auc:   {metrics.roc_auc:.3f}\n\n"
        "feature weights (standardized):\n"
        f"{coefficients}"
    )


def main() -> None:
    df = make_loan_dataset()
    model, _scaler, metrics = train_model(df)
    features = ["credit_score", "annual_income", "debt_to_income", "loan_amount"]
    print(format_report(model, features, metrics))


if __name__ == "__main__":
    main()
