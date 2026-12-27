# Heart risk classification · Batch inference with FastAPI

[Interactive study](https://danlikendy.github.io/heart-risk-ml-project/) · [Reproduction](#run)

A teaching project for tabular classification, fold-specific preprocessing and batch inference. The dataset label is the prediction target. Clinical validity has not been established.



## What the model learned

Five-fold validation on 8,685 rows (3,013 positive labels) yielded **0.5423 mean macro F1** and **0.5789 mean ROC-AUC**. The gain over a random classifier matched to training prevalence was 0.0406 macro F1. Ranking remains weak.

| Fold | CatBoost macro F1 | ROC-AUC | Majority macro F1 | Stratified random macro F1 |
|---|---:|---:|---:|---:|
| 1 | 0.54947 | 0.58719 | 0.39519 | 0.49926 |
| 2 | 0.53224 | 0.57286 | 0.39519 | 0.51259 |
| 3 | 0.54297 | 0.57937 | 0.39498 | 0.50327 |
| 4 | 0.54685 | 0.57768 | 0.39498 | 0.50443 |
| 5 | 0.53989 | 0.57745 | 0.39498 | 0.48892 |
| Mean | 0.54228 | 0.57891 | 0.39507 | 0.50169 |

Every row receives one held-out prediction. Across folds, CatBoost classified 1,334 positives and 3,663 negatives correctly. It missed 1,679 positives and produced 2,009 false positives. The demo starts from these counts. Its pooled macro F1 can differ slightly from the average across folds.

The split uses seed 42. Each fold fits imputation, categorical maps, class weights and both baselines on training rows alone. Stratified random predictions use seed 42 plus the fold number. The standard deviation of fold macro F1 was 0.0060. This describes fold variation only. No external validation or probability calibration was performed.

Reproduced with Python 3.13.7, CatBoost 1.2.10, scikit-learn 1.10.0, pandas 3.1.2 and NumPy 2.5.5.

## Implementation

| Piece | Choice |
|---|---|
| Model | CatBoost, `depth=6`, `lr=0.05`, 500 iterations, `auto_class_weights=Balanced` |
| Preprocess | Median fill on numerics; `Gender` / `Diet` maps fitted on train; frozen column order |
| Validation | Stratified 5-fold macro F1. Each fold learns its own medians and category maps from training rows only. |
| Serve | FastAPI: `POST /predict` (bundled heart_test.csv only) and `POST /predict/upload` |
| Batch | `python scripts/generate_predictions.py` → `predictions.csv` (`id`, `prediction`) |

Earlier runs fitted preprocessing before splitting and are superseded. Labels for the 966 test rows are unavailable, so their prediction counts cannot establish accuracy.

## Local use

Only load locally trained model artifacts. The upload handler accepts CSVs up to 5 MiB. Use synthetic examples only. Keep the development server bound to localhost.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --evaluate-only # fold metrics without saving artifacts
python scripts/train.py                 # artifacts/preprocessor.joblib + model
python scripts/generate_predictions.py  # predictions.csv
uvicorn src.app:app --reload            # http://127.0.0.1:8000
```

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"csv_path":"heart_test.csv"}'
```

Tests: `pytest tests/` (skips inference if you haven’t trained yet).

More: [docs/RUN.md](docs/RUN.md) · [docs/API.md](docs/API.md)

## Layout

```
src/           preprocessor, model wrapper, pipeline, FastAPI
scripts/       train / predict / evaluate
notebooks/     EDA + the same training path as scripts/train.py
tests/
heart_*.csv    train (with target) / test (features only)
predictions.csv
```

`artifacts/` is gitignored. Train locally; don’t commit `.cbm` / `.joblib`.

---

Artem Tsygantsov · [tsygantsov.ru](https://tsygantsov.ru) · MIT

## Compare class weights on the same folds

Unweighted CatBoost had a lower Brier score in all five folds. Its mean was 0.22121, compared with 0.23448 for balanced CatBoost, 0.22538 for standardized logistic regression and 0.22657 for a constant training prevalence. Lower is better.

The ranking difference was small. Removing weights changed mean ROC-AUC from 0.57891 to 0.58152 and average precision from 0.42442 to 0.42604. The original classifier remains the reference for the confusion matrix. These repeated comparisons use the same data and provide no independent clinical validation.

Run `python -m scripts.compare` from the repository root with the original dataset available.
