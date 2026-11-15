import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .common import noisy_or
from .scorer import LOW_CUTOFF
from .url_model import UrlModel, load_top_sites, load_url_dataset
from .url_rules import analyze_url

ROOT = Path(__file__).resolve().parent.parent
C_VALUES = [0.25, 0.5, 1.0, 2.0]
WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def make_pipeline(c, max_features, seed):
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                  max_features=max_features)),
        ("clf", LogisticRegression(C=c, max_iter=3000, class_weight="balanced", solver="liblinear", random_state=seed)),
    ])


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def sample_urls(urls, domains, n, seed, per_domain):
    pool = urls[urls["domain"].isin(domains)].sample(frac=1, random_state=seed)
    pool = pool.groupby("domain").head(per_domain)
    return pool.sample(n=min(n, len(pool)), random_state=seed)


def url_scores(url_model, sample):
    ml = np.array([url_model.score(u)[0] or 0.0 for u in sample["url"]])
    rule = np.array([analyze_url(u).score for u in sample["url"]])
    return ml, rule


def combine(ml, rule, weight):
    return np.array([noisy_or([weight * m, r]) for m, r in zip(ml, rule)])


def main():
    parser = argparse.ArgumentParser(description="Train the domain-name phishing URL classifier.")
    parser.add_argument("--data", required=True, help="CSV with URL and label columns, e.g. PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--phishing-label", default="0", help="Label value that means phishing (0 for PhiUSIIL)")
    parser.add_argument("--top-sites", default="", help="Optional Tranco-style ranking CSV (rank,domain) of popular sites")
    parser.add_argument("--top-n", type=int, default=10000, help="How many top sites to treat as known legitimate")
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--max-features", type=int, default=100000)
    parser.add_argument("--eval-urls", type=int, default=20000, help="Number of held-out URLs for the end-to-end check")
    parser.add_argument("--per-domain", type=int, default=3, help="Most URLs taken from one domain in the end-to-end check")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.data}")
    urls, domains, phishing_hosts = load_url_dataset(args.data, args.phishing_label)
    counts = domains["label"].value_counts().to_dict()
    print(f"{len(urls)} URLs from {len(domains)} domains (phishing={counts.get(1, 0)}, legitimate={counts.get(0, 0)})")

    train, rest = train_test_split(domains, test_size=0.30, stratify=domains["label"], random_state=args.seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=args.seed)
    print(f"Split by domain -> train={len(train)}, validation={len(val)}, test={len(test)}")

    top_sites = load_top_sites(args.top_sites, args.top_n) if args.top_sites else set()
    val_domains, test_domains = set(val["domain"]), set(test["domain"])
    train_known = set(train.loc[train["label"] == 0, "domain"])

    print("Tuning regularisation strength on the validation set")
    val_auc, tuned = {}, {}
    for c in C_VALUES:
        tuned[c] = make_pipeline(c, args.max_features, args.seed).fit(train["domain"], train["label"])
        val_auc[c] = roc_auc_score(val["label"], tuned[c].predict_proba(val["domain"])[:, 1])
        print(f"  C={c:<5} validation ROC AUC={val_auc[c]:.4f}")
    best_c = max(val_auc, key=val_auc.get)
    print(f"Best C = {best_c}")

    print("Choosing the URL model weight on validation URLs")
    val_model = UrlModel(tuned[best_c], train_known | top_sites, phishing_hosts - val_domains - test_domains)
    val_sample = sample_urls(urls, val_domains, args.eval_urls, args.seed, args.per_domain)
    val_ml, val_rule = url_scores(val_model, val_sample)
    val_weight = {w: accuracy_score(val_sample["label"], combine(val_ml, val_rule, w) >= LOW_CUTOFF) for w in WEIGHTS}
    for w, acc in val_weight.items():
        print(f"  weight={w:<4} validation accuracy={acc:.4f}")
    best_weight = max(val_weight, key=val_weight.get)
    print(f"Best weight = {best_weight}")

    train_full = pd.concat([train, val])
    pipeline = make_pipeline(best_c, args.max_features, args.seed).fit(train_full["domain"], train_full["label"])
    known = set(train_full.loc[train_full["label"] == 0, "domain"]) | top_sites
    eval_model = UrlModel(pipeline, known, phishing_hosts - test_domains, best_weight)
    url_model = UrlModel(pipeline, known, phishing_hosts, best_weight)
    if top_sites:
        print(f"Top sites: {len(top_sites)} loaded, {len(top_sites & phishing_hosts)} host phishing and are treated as shared platforms")

    test_prob = pipeline.predict_proba(test["domain"])[:, 1]
    domain_metrics = scores(test["label"], test_prob >= 0.5)
    domain_metrics["roc_auc"] = roc_auc_score(test["label"], test_prob)
    domain_metrics["confusion_matrix"] = confusion_matrix(test["label"], test_prob >= 0.5).tolist()
    train_acc = accuracy_score(train_full["label"], pipeline.predict(train_full["domain"]))
    print(f"Unseen domains: accuracy={domain_metrics['accuracy']:.4f} f1={domain_metrics['f1']:.4f} "
          f"roc_auc={domain_metrics['roc_auc']:.4f}")
    print(f"Fit check: train accuracy={train_acc:.4f} test accuracy={domain_metrics['accuracy']:.4f}")

    sample = sample_urls(urls, test_domains, args.eval_urls, args.seed, args.per_domain)
    start = time.perf_counter()
    ml, rule = url_scores(eval_model, sample)
    ms_per_url = (time.perf_counter() - start) * 1000 / len(sample)
    end_to_end = {
        "rules_only": scores(sample["label"], rule >= LOW_CUTOFF),
        "ml_only": scores(sample["label"], ml >= 0.5),
        "combined": scores(sample["label"], combine(ml, rule, best_weight) >= LOW_CUTOFF),
    }
    for name, m in end_to_end.items():
        print(f"  {name:10s} accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} recall={m['recall']:.4f}")

    joblib.dump(url_model, models_dir / "url_model.joblib")
    summary = {
        "dataset": str(args.data),
        "urls": len(urls),
        "domains": len(domains),
        "class_counts": {"phishing": int(counts.get(1, 0)), "legitimate": int(counts.get(0, 0))},
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "best_c": best_c,
        "validation_auc": {str(k): round(v, 4) for k, v in val_auc.items()},
        "train_accuracy": train_acc,
        "test_domains": domain_metrics,
        "known_domains": len(url_model.known_domains),
        "shared_domains": len(url_model.shared_domains),
        "top_sites": len(top_sites),
        "end_to_end_urls": len(sample),
        "end_to_end_per_domain": args.per_domain,
        "validation_weight_accuracy": {str(k): round(v, 4) for k, v in val_weight.items()},
        "end_to_end_weight": best_weight,
        "end_to_end": end_to_end,
        "ms_per_url": round(ms_per_url, 4),
    }
    with open(reports_dir / "url_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Model saved to {models_dir / 'url_model.joblib'}")


if __name__ == "__main__":
    main()
