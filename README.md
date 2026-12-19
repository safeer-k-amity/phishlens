# PhishLens: Explainable Phishing Link Detection from the Site Name

BCA Major Project, Amity University Online.

PhishLens checks whether a link is likely to be a phishing site **without opening the page**.
It reads only the site name (hostname) of the link, scores it with two machine-learning
models, and explains the score in plain English.

## What is in this folder

```
02 Code/phishlens
├── app/                     Flask web application
│   ├── app.py               routes and SQLite history
│   ├── templates/index.html single-page interface
│   └── static/              style.css, app.js (plain JavaScript)
├── src/phishlens/
│   ├── features.py          URL normalization + 22 hostname features + path warnings
│   ├── audit.py             shortcut audit of the dataset
│   ├── train.py             training, cross-validation, test, McNemar test, figures
│   └── predictor.py         loads the model, scores a URL, builds explanations
├── tests/                   pytest tests for features and the web app (13 tests)
├── models/                  trained models (phishlens_model.joblib + phishlens_ngram.joblib)
├── results/                 metrics.json, audit.json, figures/, screenshots/
├── data/                    place PhiUSIIL_Phishing_URL_Dataset.csv here (see below)
├── requirements.txt
├── run_app.bat              Windows: start the app
└── retrain.bat              Windows: rebuild the audit, model and figures
```

## Running the app (Windows)

1. Install Python 3.11 or newer from python.org (tick "Add Python to PATH").
2. Double-click `run_app.bat`. The first run installs the libraries.
3. Open <http://127.0.0.1:5000> in a browser.

Manual steps (any OS):

```
python -m pip install -r requirements.txt
python app/app.py
```

The trained model is already in `models/`, so the dataset is only needed to retrain.

## Rebuilding the results

1. Download the PhiUSIIL Phishing URL dataset (CC BY 4.0) from the UCI Machine Learning
   Repository: <https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset>
2. Unzip `PhiUSIIL_Phishing_URL_Dataset.csv` into `data/`.
3. Double-click `retrain.bat`, or run:

```
set PYTHONPATH=src
python -m phishlens.audit
python -m phishlens.train
```

Training takes about 3 minutes on a laptop. With the same library versions the
numbers match `results/metrics.json`, because every random step uses seed 42.

## Running the tests

```
python -m pytest -q tests
```

## Main results (held-out test set: 44,192 hostnames from domains never seen in training)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | False positive rate |
|---|---|---|---|---|---|---|
| Logistic Regression | 84.64% | 89.57% | 68.68% | 0.778 | 0.861 | 5.13% |
| Decision Tree | 85.27% | 91.83% | 68.38% | 0.784 | 0.869 | 3.90% |
| Random Forest | 85.07% | 90.13% | 69.38% | 0.784 | 0.868 | 4.87% |
| Gradient Boosting | 85.57% | 92.18% | 68.92% | 0.789 | 0.876 | 3.75% |
| Char n-gram LR | 87.29% | 91.32% | 74.57% | 0.821 | 0.919 | 4.55% |
| **Hybrid (GB + n-gram), used in the app** | **87.89%** | **95.35%** | **72.55%** | **0.824** | **0.920** | **2.27%** |

Why not 99%? On the raw URLs, a one-line rule ("starts with https://www.") already scores
98.95%, because every legitimate URL in the dataset has that exact shape. PhishLens strips
those shortcuts and learns from the site name only. See `results/audit.json`.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/check` | `{"url": "..."}` | risk 0-100, verdict, reasons, advisories |
| POST | `/api/batch` | `{"urls": [...]}` (max 100) | list of risk + verdict |
| GET | `/api/history` | | last 20 checks |
| DELETE | `/api/history` | | clears history |
| GET | `/api/health` | | `{"status": "ok"}` |

## Dataset and licence

Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL
detection framework based on similarity index and incremental learning. *Computers & Security,
136*, 103545. https://doi.org/10.1016/j.cose.2023.103545 (dataset licensed CC BY 4.0).
