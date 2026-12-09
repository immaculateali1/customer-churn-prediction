"""
Customer Churn Prediction
Run:
    python -m pip install -r requirements.txt
    python train_churn_model.py

Creates synthetic data, compares two classifiers, evaluates the best model,
and saves charts and a trained model. The data is synthetic.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
DATA_PATH = DATA_DIR / "customer_churn.csv"
RANDOM_STATE = 42


def make_synthetic_data(path: Path, rows: int = 1500) -> pd.DataFrame:
    """Generate a deterministic, illustrative subscription dataset."""
    rng = np.random.default_rng(RANDOM_STATE)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=rows,
        p=[0.55, 0.27, 0.18],
    )
    internet = rng.choice(["Fiber", "DSL", "None"], size=rows, p=[0.48, 0.37, 0.15])
    payment = rng.choice(
        ["Electronic check", "Bank transfer", "Credit card"],
        size=rows,
        p=[0.42, 0.30, 0.28],
    )
    tenure = rng.integers(1, 73, size=rows)
    monthly_charges = np.round(rng.normal(72, 22, size=rows).clip(18, 145), 2)
    support_calls = rng.poisson(1.1, size=rows).clip(0, 8)
    paperless = rng.choice(["Yes", "No"], size=rows, p=[0.68, 0.32])
    add_on = rng.choice(["Yes", "No"], size=rows, p=[0.46, 0.54])

    logit = (
        -1.35
        + 1.05 * (contract == "Month-to-month")
        - 0.75 * (contract == "Two year")
        + 0.55 * (payment == "Electronic check")
        + 0.18 * support_calls
        - 0.025 * tenure
        + 0.012 * (monthly_charges - 70)
        + 0.35 * (internet == "Fiber")
        - 0.35 * (add_on == "Yes")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "support_calls": support_calls,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "paperless_billing": paperless,
            "has_addon": add_on,
            "churn": churn,
        }
    )
    df.to_csv(path, index=False)
    return df


def main() -> None:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = make_synthetic_data(DATA_PATH)

    target = "churn"
    numeric_features = ["tenure_months", "monthly_charges", "support_calls"]
    categorical_features = [
        "contract_type",
        "internet_service",
        "payment_method",
        "paperless_billing",
        "has_addon",
    ]
    X = df[numeric_features + categorical_features]
    y = df[target]

    print("Dataset shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Churn rate:", f"{y.mean():.1%}")

    counts = y.value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(["Stayed", "Churned"], [counts.get(0, 0), counts.get(1, 0)])
    plt.title("Customer Churn Distribution")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "churn_distribution.png", dpi=160)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    results = []
    fitted = {}
    for name, estimator in models.items():
        model = Pipeline(
            steps=[("preprocess", preprocess), ("classifier", estimator)]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )
        fitted[name] = model

    comparison = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    comparison.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    plt.figure(figsize=(7, 4))
    plt.bar(comparison["model"], comparison["roc_auc"])
    plt.ylim(0, 1)
    plt.title("Model Comparison (ROC-AUC)")
    plt.ylabel("ROC-AUC")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_comparison.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Stayed", "Churned"], ax=ax
    )
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    importance = permutation_importance(
        best_model, X_test, y_test, n_repeats=8,
        random_state=RANDOM_STATE, scoring="roc_auc"
    )
    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance": importance.importances_mean,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    top = importance_df.head(8).sort_values("importance")
    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"], top["importance"])
    plt.title("Permutation Feature Importance")
    plt.xlabel("Mean decrease in ROC-AUC when shuffled")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_importance.png", dpi=160)
    plt.close()

    report = classification_report(
        y_test, predictions, target_names=["Stayed", "Churned"], zero_division=0
    )
    metrics_text = (
        "CUSTOMER CHURN MODEL RESULTS\n"
        "Synthetic demonstration data — not real-world performance evidence.\n\n"
        f"Selected model: {best_name}\n"
        f"Accuracy: {accuracy_score(y_test, predictions):.3f}\n"
        f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}\n\n"
        "Classification report:\n"
        f"{report}\n"
    )
    (OUT_DIR / "model_metrics.txt").write_text(metrics_text, encoding="utf-8")
    joblib.dump(best_model, OUT_DIR / "best_churn_model.joblib")

    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print("\nSelected model:", best_name)
    print(report)
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
