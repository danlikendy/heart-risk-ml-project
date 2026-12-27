"""Compare fixed classifiers on identical folds without tuning on held-out rows."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.train import ROOT, TARGET_COL, HeartRiskPreprocessor, classifier


def compare(data):
    y = data[TARGET_COL].to_numpy(dtype=int)
    if set(y) != {0, 1} or not data.id.is_unique:
        raise ValueError("Expected unique IDs and two labels")
    records = []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(data, y)):
        prep = HeartRiskPreprocessor().fit(data.iloc[tr])
        train, valid = prep.transform(data.iloc[tr]), prep.transform(data.iloc[va])
        scores = {"prevalence": np.full(len(va), y[tr].mean())}
        models = {
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "balanced": classifier(),
            "unweighted": classifier().set_params(auto_class_weights="None"),
        }
        for name, estimator in models.items():
            scores[name] = estimator.fit(train, y[tr]).predict_proba(valid)[:, 1]
        for name, p in scores.items():
            records.append(dict(model=name, fold=fold + 1, auc=roc_auc_score(y[va], p),
                                ap=average_precision_score(y[va], p),
                                brier=brier_score_loss(y[va], p)))
    return pd.DataFrame(records)


if __name__ == "__main__":
    results = compare(pd.read_csv(ROOT / "heart_train.csv"))
    print(results.groupby("model")[["auc", "ap", "brier"]].mean().round(5))
    print(results.pivot(index="fold", columns="model", values="brier").round(5))
