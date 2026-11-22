# AI-Based Phishing Detection and Cybersecurity Awareness System

A web-based prototype that analyses a submitted email (with PDF or TXT attachments) or URL, estimates its phishing risk, explains the result and provides awareness material.

## Features

- Streamlit web interface for submitting email text (with optional sender/subject), PDF and TXT attachments, or a single URL
- Attachment scanning: reads the text and links inside PDF and TXT files and checks PDFs for JavaScript, launch actions, embedded files, password protection, forms that send data, and files whose content does not match their name
- Phishing indicator extraction: suspicious URLs, urgency, sender/domain mismatch, Reply-To mismatch, brand impersonation, look-alike domains, link-text mismatch, risky attachments, requests for sensitive information
- TF-IDF + Logistic Regression text classifier trained on a labelled public dataset
- Domain-name URL classifier (character n-grams) with a list of known legitimate domains, used when a single URL is checked
- Combined risk score (ML probability + rule score) with Low / Medium / High levels and a written explanation
- Recommended actions, awareness tips and a short quiz
- SQLite history of all analyses with filtering and CSV export
- Evaluation with accuracy, precision, recall, F1-score, ROC AUC and a confusion matrix, plus a set of simulated test emails
- Cross-source evaluation: the email model is tested on a source dataset it has never seen

## Project structure

```
app.py                      Streamlit application
phishing/
  preprocess.py             dataset loading and text cleaning
  url_rules.py              URL analysis rules
  indicators.py             email indicator extraction
  scorer.py                 ML + rule risk scoring
  awareness.py              tips, actions and quiz content
  storage.py                SQLite history
  train.py                  email model training and evaluation
  attachments.py            PDF and TXT attachment scanning
  sample_attachments.py     creates safe sample attachments for tests and demos
  url_model.py              URL dataset loading and the URL model
  train_url.py              URL model training and evaluation
  cross_source.py           leave-one-source-out evaluation of the email model
  evaluate_samples.py       evaluation on simulated emails
samples/simulated_emails.json
samples/attachments/        sample PDF and TXT attachments
tests/test_rules.py
data/                       place the dataset CSV here
models/                     trained model is saved here
reports/                    metrics.json, confusion_matrix.png, url_metrics.json, cross_source.json, simulated_results.csv
```

## Dataset

Recommended: **Phishing Email Dataset** by Naser Abdullah Alam (Kaggle)
https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Download `phishing_email.csv` (about 82,000 emails combined from Enron, Ling, CEAS, Nazario, Nigerian Fraud and SpamAssassin, columns `text_combined` and `label`) and put it in `data/`.

The loader also accepts other common formats, for example the Kaggle "Phishing Emails" dataset (`Email Text` / `Email Type`) or any of the individual source files with `subject`, `body` and `label` columns. Keep the individual source files (`CEAS_08.csv`, `Enron.csv`, `Ling.csv`, `Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv`) in `data/` as well if you want to run the cross-source evaluation.

For the URL model:

- **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository), https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset. Put `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/`. In this dataset label 0 means phishing.
- Optional: the **Tranco** list of popular sites, https://tranco-list.eu. Save the top-sites CSV as `data/tranco_top_sites.csv`. The top 10,000 sites are treated as known legitimate, except domains that host phishing in the URL dataset.

The URL model only looks at the registered domain name (for example `paypal.com` in `https://www.paypal.com/signin`). In the PhiUSIIL dataset every legitimate URL is a bare homepage, so a model trained on full URLs would learn that any link with a path is phishing. Paths, subdomains and other link details are handled by the rule checks instead.

## Setup

Requires Python 3.11 or newer. The pinned versions in `requirements.txt` were tested with Python 3.13.

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On macOS the system `python3` may be too old; install a newer one with `brew install python@3.13` and create the venv with `python3.13 -m venv .venv`.

Windows:

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train and evaluate

```
python -m phishing.train --data data/phishing_email.csv
python -m phishing.train_url --data data/PhiUSIIL_Phishing_URL_Dataset.csv --top-sites data/tranco_top_sites.csv
python -m phishing.cross_source
python -m phishing.evaluate_samples
python -m unittest discover -s tests -v
```

Use `--sample 20000` with the train command for a faster first run. The full dataset takes about 1 to 2 minutes. The URL model trains in about 30 seconds and the cross-source evaluation takes about 2 minutes.

Training creates `models/phishing_model.joblib` and `models/url_model.joblib`. Retrain after changing the scikit-learn version, because saved models are not guaranteed to load across versions. Without a trained model the app still runs, using rule-based checks only.

## Attachments

Only `.pdf` and `.txt` files are scanned, up to 10 MB each. Files are read in memory and never opened or run. The email body and each attachment are scored separately by the text classifier and the highest result is used, so a harmless file cannot hide a dangerous one. Attachments with fewer than 20 words are checked with rules only, because the classifier is not reliable on a few words.

The sample attachments in `samples/attachments/` are used by the tests and the simulated evaluation. To recreate them:

```
python -m phishing.sample_attachments
```

## Run the app

```
streamlit run app.py
```

The app opens at http://localhost:8501. Analysis history is stored in `data/history.db`, which is created automatically.
