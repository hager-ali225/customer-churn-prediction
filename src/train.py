"""Train and evaluate churn prediction models, then save the best one.

Pipeline: Data -> Model -> Evaluation -> save artifacts (used by the API).
Run from the project root:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the raw Telco churn data."""
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    # TotalCharges has blank strings for customers with tenure 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_data()
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    print(f"Rows: {len(df)} | Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        results[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "test_precision": round(float(precision_score(y_test, pred)), 4),
            "test_recall": round(float(recall_score(y_test, pred)), 4),
            "test_f1": round(float(f1_score(y_test, pred)), 4),
        }
        fitted[name] = pipe
        print(name, results[name])

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    best = fitted[best_name]
    print(f"\nBest model (by CV ROC-AUC): {best_name}")
    print(classification_report(y_test, best.predict(X_test), target_names=["No churn", "Churn"]))

    joblib.dump({"model": best, "features": list(X.columns), "name": best_name}, MODEL_PATH)
    (REPORTS / "metrics.json").write_text(json.dumps({"best_model": best_name, "results": results}, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=["No churn", "Churn"], ax=ax)
    ax.set_title(f"Confusion matrix - {best_name}")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(best, X_test, y_test, ax=ax)
    ax.set_title(f"ROC curve - {best_name}")
    fig.tight_layout(); fig.savefig(REPORTS / "roc_curve.png", dpi=150); plt.close(fig)
    print("Saved model and reports.")


if __name__ == "__main__":
    main()
