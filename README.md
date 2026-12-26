# Heart risk classification · Batch inference with FastAPI

[Interactive study](https://danlikendy.github.io/heart-risk-ml-project/) · [Reproduction](#run)

A teaching project for tabular classification, fold-specific preprocessing and batch inference. The dataset label is the prediction target. Clinical validity has not been established.



---

## Problem

Train: **8 685** patients, **26** clinical fields (labs, vitals, habits, income). Target: high vs low attack risk. **~35% / 65%** split. Nine columns have missing values on the same **243** rows. The cause is unknown.

If you optimize accuracy you mostly predict “low”. Screening cares about the minority class. I used **F1-macro**.

## What I shipped

| Piece | Choice |
|---|---|
| Model | CatBoost, `depth=6`, `lr=0.05`, 500 iterations, `auto_class_weights=Balanced` |
| Preprocess | Median fill on numerics; `Gender` / `Diet` maps fitted on train; frozen column order |
| Validation | Stratified 5-fold macro F1. Each fold learns its own medians and category maps from training rows only. |
| Serve | FastAPI: `POST /predict` (bundled heart_test.csv only) and `POST /predict/upload` |
| Batch | `python scripts/generate_predictions.py` → `predictions.csv` (`id`, `prediction`) |

The previous macro F1 of 0.54 ± 0.008 used preprocessing fitted before splitting. Re-run `scripts/train.py` for a fold-isolated estimate. Only after evaluation does the script fit the deployment artifacts on all training rows. Labels for the 966 test rows are unavailable, so their prediction counts cannot establish accuracy.

## Local use

Only load locally trained model artifacts. The upload handler accepts CSVs up to 5 MiB. Use synthetic examples only. Keep the development server bound to localhost.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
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
