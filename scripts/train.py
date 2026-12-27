"""Train preprocessor + CatBoost, print stratified CV F1-macro, write artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import catboost as cb

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, MODEL_PATH, PREPROCESSOR_PATH, TARGET_COL
from src.model import HeartRiskModel
from src.preprocessing import HeartRiskPreprocessor


def classifier() -> cb.CatBoostClassifier:
    return cb.CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, random_seed=42,
        verbose=False, auto_class_weights="Balanced", allow_writing_files=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    train = pd.read_csv(ROOT / "heart_train.csv")
    y = train[TARGET_COL].astype(int).to_numpy()
    if not train["id"].is_unique or set(y) != {0, 1}:
        raise ValueError("Expected unique IDs and both binary labels")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    predictions = np.full(len(y), -1)
    for fold, (tr, va) in enumerate(cv.split(train, y), start=1):
        prep = HeartRiskPreprocessor().fit(train.iloc[tr])
        X_train = prep.transform(train.iloc[tr])
        X_valid = prep.transform(train.iloc[va])
        model = classifier().fit(X_train, y[tr])
        pred = model.predict(X_valid).reshape(-1).astype(int)
        predictions[va] = pred
        auc = roc_auc_score(y[va], model.predict_proba(X_valid)[:, 1])
        row = [f1_score(y[va], pred, average="macro"), auc]
        for strategy in ("most_frequent", "stratified"):
            dummy = DummyClassifier(strategy=strategy, random_state=42 + fold)
            guess = dummy.fit(X_train, y[tr]).predict(X_valid)
            row.append(f1_score(y[va], guess, average="macro"))
        scores.append(row)

    if (predictions < 0).any():
        raise RuntimeError("Missing out-of-fold predictions")
    print("Fold   Macro-F1   ROC-AUC   Majority-F1   Stratified-F1")
    for i, row in enumerate(scores, 1):
        print(i, *[f"{v:.5f}" for v in row])
    print("Mean", np.mean(scores, axis=0))
    print("Fold SD", np.std(scores, axis=0))
    print("Out-of-fold counts (rows=true, columns=predicted)")
    print(confusion_matrix(y, predictions, labels=[0, 1]))
    if args.evaluate_only:
        return

    model = classifier()
    preprocessor = HeartRiskPreprocessor().fit(train)
    model.fit(preprocessor.transform(train), y)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor.save(PREPROCESSOR_PATH)
    HeartRiskModel(estimator=model).save(MODEL_PATH)
    print(f"saved {PREPROCESSOR_PATH}")
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
