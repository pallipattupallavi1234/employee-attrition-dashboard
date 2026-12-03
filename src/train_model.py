"""
Train, compare and save the attrition prediction model.

Run:  python src/train_model.py
      python src/train_model.py path/to/other.csv     (e.g. the real IBM dataset)

Outputs (in models/):
    attrition_model.joblib   - best full pipeline (preprocessing + classifier)
    metadata.json            - metrics, ROC curve, confusion matrix, importances,
                               feature list and default values (used by the app)
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "hr_attrition.csv"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42

# Columns with no predictive value (constant or just an ID)
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def load_data(path: Path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = (df["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=["Attrition"])
    return X, y


def build_preprocessor(X: pd.DataFrame, scale: bool):
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    num_step = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("num", num_step, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    return pre, cat_cols, num_cols


def main():
    if not DATA_PATH.exists():
        sys.exit(f"Dataset not found: {DATA_PATH}\nRun  python src/generate_data.py  first.")

    X, y = load_data(DATA_PATH)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features, attrition rate = {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": (True, LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": (False, RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
        "Gradient Boosting": (False, HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=250,
            class_weight="balanced", random_state=RANDOM_STATE)),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, (scale, clf) in candidates.items():
        pre, _, _ = build_preprocessor(X, scale)
        pipe = Pipeline([("prep", pre), ("model", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
            "cv_roc_auc": cv_auc,
        }
        fitted[name] = (pipe, proba, pred)
        print(f"{name:<20} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name].items()))

    # HR cares about catching leavers, so pick by F1 (balances precision and recall)
    best = max(results, key=lambda n: results[n]["f1"])
    pipe, proba, pred = fitted[best]
    print(f"\nBest model (highest F1): {best}")

    # ROC curve and confusion matrix on the held-out test set
    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 100)
    cm = confusion_matrix(y_test, pred).tolist()

    # Permutation importance on the RAW input columns (easy to explain in viva)
    imp = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=RANDOM_STATE)
    importance = sorted(
        ({"feature": f, "importance": float(m)} for f, m in zip(X.columns, imp.importances_mean)),
        key=lambda d: d["importance"], reverse=True)[:15]

    # Default values used by the app for fields not shown on the prediction form
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    defaults = {}
    for c in X.columns:
        defaults[c] = str(X[c].mode().iloc[0]) if c in cat_cols else float(X[c].median())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "attrition_model.joblib")
    meta = {
        "best_model": best,
        "threshold": 0.5,
        "n_rows": int(len(X)),
        "attrition_rate": float(y.mean()),
        "features": X.columns.tolist(),
        "categorical": cat_cols,
        "defaults": defaults,
        "metrics": results,
        "confusion_matrix": cm,
        "roc": {"fpr": [round(float(v), 4) for v in fpr[::step]],
                "tpr": [round(float(v), 4) for v in tpr[::step]]},
        "importance": importance,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved model + metadata to {MODEL_DIR}")


if __name__ == "__main__":
    main()
