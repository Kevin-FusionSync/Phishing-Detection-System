from urllib.parse import urlparse

import pandas as pd

from .url_rules import BRAND_DOMAINS, extract_urls, registrable_domain

URL_COLUMNS = ["url", "urls", "link", "domain"]
LABEL_COLUMNS = ["label", "status", "class", "type", "is_phishing"]


def first_url(text):
    text = (text or "").strip()
    if not any(ch.isspace() for ch in text):
        return text
    found = extract_urls(text)
    return found[0] if found else text


def url_domain(url):
    url = (url or "").strip()
    try:
        parsed = urlparse(url if "://" in url else "http://" + url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return ""
    return registrable_domain(host)


def _find_column(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for name in candidates:
        if name in lookup:
            return lookup[name]
    return None


def load_url_dataset(path, phishing_label=0):
    df = pd.read_csv(path, low_memory=False)
    url_col = _find_column(df.columns, URL_COLUMNS)
    label_col = _find_column(df.columns, LABEL_COLUMNS)
    if url_col is None or label_col is None:
        raise ValueError(f"Could not find URL/label columns in {path}. Columns: {list(df.columns)}")

    urls = pd.DataFrame({
        "url": df[url_col].astype(str).str.strip(),
        "label": (df[label_col].astype(str).str.strip().str.lower() == str(phishing_label).lower()).astype(int),
    }).drop_duplicates("url")
    if urls["label"].nunique() < 2:
        raise ValueError(f"Label value {phishing_label!r} does not split {path} into phishing and legitimate URLs. "
                         "Check --phishing-label.")
    urls["domain"] = urls["url"].map(url_domain)
    urls = urls[urls["domain"].str.contains(".", regex=False)]

    labels = urls.groupby("domain")["label"].agg(["min", "max"])
    phishing_hosts = set(labels.index[labels["max"] == 1])
    consistent = labels.index[labels["min"] == labels["max"]]
    urls = urls[urls["domain"].isin(consistent)].reset_index(drop=True)
    domains = urls.groupby("domain")["label"].first().reset_index()
    return urls, domains, phishing_hosts


def load_top_sites(path, limit):
    sites = pd.read_csv(path, header=None, names=["rank", "domain"], nrows=limit)
    return set(sites["domain"].astype(str).str.strip().str.lower())


class UrlModel:
    def __init__(self, pipeline, known_domains, phishing_hosts=(), weight=0.5):
        self.pipeline = pipeline
        known = frozenset(known_domains) | {d for v in BRAND_DOMAINS.values() for d in v}
        self.shared_domains = known & frozenset(phishing_hosts)
        self.known_domains = known - self.shared_domains
        self.weight = weight

    def _phishing_index(self):
        return list(self.pipeline.named_steps["clf"].classes_).index(1)

    def score_domain(self, domain):
        if not domain or "." not in domain:
            return None, None
        if domain in self.shared_domains:
            return None, "shared"
        if domain in self.known_domains:
            return 0.0, "known"
        prob = self.pipeline.predict_proba([domain])[0][self._phishing_index()]
        return float(prob), "model"

    def score(self, url):
        return self.score_domain(url_domain(url))
