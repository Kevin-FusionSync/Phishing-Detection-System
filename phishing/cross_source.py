import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from .preprocess import load_dataset
from .train import make_classifier, make_vectorizer

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]


def main():
    parser = argparse.ArgumentParser(description="Train on all sources but one and test on the source left out.")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--c", type=float, default=10.0)
    parser.add_argument("--max-features", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "reports" / "cross_source.json"))
    args = parser.parse_args()

    data = {}
    for name in args.sources:
        path = Path(args.data_dir) / f"{name}.csv"
        if not path.exists():
            print(f"Skipping {name}: {path} not found")
            continue
        data[name] = load_dataset(path)
        print(f"Loaded {name}: {len(data[name])} emails")
    if len(data) < 2:
        raise SystemExit("At least two source files are needed for a cross-source evaluation.")

    results = []
    for held_out in data:
        train = pd.concat([data[s] for s in data if s != held_out])
        test = data[held_out]
        model = Pipeline([
            ("tfidf", make_vectorizer(args.max_features)),
            ("clf", make_classifier(args.c, args.seed)),
        ]).fit(train["clean"], train["label"])
        pred = model.predict(test["clean"])
        phishing = test["label"] == 1
        row = {
            "source": held_out,
            "emails": len(test),
            "phishing": int(phishing.sum()),
            "legitimate": int((~phishing).sum()),
            "accuracy": accuracy_score(test["label"], pred),
            "phishing_caught": float((pred[phishing.values] == 1).mean()) if phishing.any() else None,
            "legitimate_passed": float((pred[~phishing.values] == 0).mean()) if (~phishing).any() else None,
        }
        results.append(row)
        print(f"  {held_out:15s} accuracy={row['accuracy']:.4f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"c": args.c, "max_features": args.max_features, "results": results}, fh, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
