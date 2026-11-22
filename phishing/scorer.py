from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from .attachments import MIN_WORDS, analyze_attachment
from .awareness import recommended_actions, tips_for
from .common import Finding, noisy_or
from .indicators import extract_indicators
from .preprocess import clean_text
from .url_model import first_url

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "phishing_model.joblib"
URL_MODEL_PATH = ROOT / "models" / "url_model.joblib"

ML_WEIGHT = 0.9
URL_ML_WEIGHT = 0.5
LOW_CUTOFF = 0.35
HIGH_CUTOFF = 0.65


def strongest_findings(findings):
    strongest = {}
    for f in findings:
        if f.name not in strongest or f.weight > strongest[f.name].weight:
            strongest[f.name] = f
    return sorted(strongest.values(), key=lambda f: f.weight, reverse=True)


def rule_findings(body, sender="", url=""):
    findings, url_reports = extract_indicators(body, sender=sender, url=url)
    unique = strongest_findings(findings)
    return unique, url_reports, noisy_or(f.weight for f in unique)


def risk_level(score):
    if score >= HIGH_CUTOFF:
        return "High"
    if score >= LOW_CUTOFF:
        return "Medium"
    return "Low"


@dataclass
class AnalysisResult:
    risk_score: float
    risk_level: str
    ml_probability: Optional[float]
    rule_score: float
    indicators: list
    urls: list
    top_terms: list
    explanation: list
    actions: list
    tips: list = field(default_factory=list)
    attachments: list = field(default_factory=list)

    def to_dict(self):
        return {
            "risk_score": round(self.risk_score, 4),
            "risk_level": self.risk_level,
            "ml_probability": None if self.ml_probability is None else round(self.ml_probability, 4),
            "rule_score": round(self.rule_score, 4),
            "indicators": [f.to_dict() for f in self.indicators],
            "urls": [u.to_dict() for u in self.urls],
            "top_terms": self.top_terms,
            "explanation": self.explanation,
            "actions": self.actions,
            "tips": self.tips,
            "attachments": [a.to_dict() for a in self.attachments],
        }


class PhishingDetector:
    def __init__(self, model_path=MODEL_PATH, url_model_path=URL_MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = joblib.load(self.model_path) if self.model_path.exists() else None
        self._feature_names = None
        self.url_model_path = Path(url_model_path)
        self.url_model = joblib.load(self.url_model_path) if self.url_model_path.exists() else None

    @property
    def has_model(self):
        return self.model is not None

    @property
    def has_url_model(self):
        return self.url_model is not None

    def _phishing_index(self):
        classes = list(self.model.named_steps["clf"].classes_)
        return classes.index(1)

    def predict_proba(self, text):
        cleaned = clean_text(text)
        if self.model is None or not cleaned:
            return None, []
        prob = float(self.model.predict_proba([cleaned])[0][self._phishing_index()])
        return prob, self._top_terms(cleaned)

    def _top_terms(self, cleaned, k=8):
        vectorizer = self.model.named_steps["tfidf"]
        clf = self.model.named_steps["clf"]
        row = vectorizer.transform([cleaned]).tocsr()
        if row.nnz == 0:
            return []
        coef = clf.coef_[0] if self._phishing_index() == 1 else -clf.coef_[0]
        contributions = row.data * coef[row.indices]
        if self._feature_names is None:
            self._feature_names = vectorizer.get_feature_names_out()
        names = self._feature_names
        order = np.argsort(contributions)[::-1]
        return [
            (str(names[row.indices[i]]), round(float(contributions[i]), 4))
            for i in order[:k]
            if contributions[i] > 0
        ]

    def assess_attachment(self, name, data):
        report = analyze_attachment(name, data)
        if report.text.strip():
            text_findings, _, _ = rule_findings(report.text)
            report.findings += [Finding(f.name, f.category, f.weight, f"In {report.name}: {f.detail}")
                                for f in text_findings]
        report.findings = strongest_findings(report.findings)
        if report.words >= MIN_WORDS:
            report.ml_probability, report.top_terms = self.predict_proba(report.text)
        if report.ml_probability is None:
            report.risk_score = report.score
        else:
            report.risk_score = noisy_or([ML_WEIGHT * report.ml_probability, report.score])
        report.risk_level = risk_level(report.risk_score)
        return report

    def analyze(self, text="", url="", sender="", subject="", attachments=()):
        body = "\n".join(part for part in (subject, text) if part and part.strip())
        url = first_url(url) if url else ""
        unique, url_reports, _ = rule_findings(body, sender=sender, url=url)
        reports = [self.assess_attachment(name, data) for name, data in attachments]
        unique = strongest_findings(unique + [f for r in reports for f in r.findings])
        rule_score = noisy_or(f.weight for f in unique)
        candidates = []
        if body:
            prob, body_terms = self.predict_proba(body)
            if prob is not None:
                candidates.append((prob, body_terms, ""))
        candidates += [(r.ml_probability, r.top_terms, r.name) for r in reports if r.ml_probability is not None]
        content = bool(body) or any(r.text.strip() for r in reports)

        url_only = not content and not reports and bool(url)
        url_status = None
        ml_source = ""
        if candidates:
            ml_prob, terms, ml_source = max(candidates, key=lambda c: c[0])
        elif content:
            ml_prob, terms = None, []
        elif url_only and self.url_model is not None:
            ml_prob, url_status = self.url_model.score(url)
            terms = []
        else:
            ml_prob, terms = None, []

        weight = getattr(self.url_model, "weight", URL_ML_WEIGHT) if url_only else ML_WEIGHT
        if ml_prob is None:
            score = rule_score
        else:
            score = noisy_or([weight * ml_prob, rule_score])

        level = risk_level(score)
        return AnalysisResult(
            risk_score=score,
            risk_level=level,
            ml_probability=ml_prob,
            rule_score=rule_score,
            indicators=unique,
            urls=url_reports,
            top_terms=terms,
            explanation=self._explain(level, score, ml_prob, unique, terms, content, url_status, reports, ml_source),
            actions=recommended_actions(level),
            tips=tips_for(unique),
            attachments=reports,
        )

    def _explain(self, level, score, ml_prob, findings, terms, has_text, url_status=None, reports=(), ml_source=""):
        lines = [f"Overall risk is {level} ({score:.0%})."]
        if url_status == "known":
            lines.append("The domain is on the list of known legitimate sites, so the URL model treats it as safe. "
                         "The rule checks still apply.")
        elif url_status == "shared":
            lines.append("The link is on a shared platform where anyone can publish pages, such as cloud storage or a "
                         "site builder, so the domain says nothing about this page. Only the rule checks were used.")
        elif url_status == "model":
            lines.append(f"The URL model estimates a {ml_prob:.0%} probability that this domain is used for phishing.")
        elif ml_prob is not None and ml_source:
            lines.append(f"The text classifier's highest phishing probability is {ml_prob:.0%}, for {ml_source}. "
                         f"The email body and each attachment with at least {MIN_WORDS} words are checked separately.")
        elif ml_prob is not None:
            lines.append(f"The text classifier estimates a {ml_prob:.0%} probability that this content is phishing.")
        elif has_text and self.model is None:
            lines.append("The text classifier is not trained yet, so only rule-based checks were used.")
        elif reports:
            lines.append("No readable text was found, so only rule-based checks were used.")
        else:
            lines.append("Only a link was submitted, so the result is based on URL rules.")
        scanned = [r for r in reports if not r.error]
        if scanned:
            worst = max(scanned, key=lambda r: r.risk_score)
            lines.append(f"{len(scanned)} attachment(s) scanned. The riskiest is {worst.name} "
                         f"({worst.risk_level}, {worst.risk_score:.0%}).")
        for r in reports:
            if r.error:
                lines.append(f"{r.name} was not scanned: {r.error}")
        if findings:
            names = ", ".join(f.name.lower() for f in findings[:3])
            lines.append(f"{len(findings)} warning sign(s) were found. The strongest: {names}.")
        else:
            lines.append("No rule-based warning signs were detected.")
        if terms:
            lines.append("Words that pushed the classifier toward phishing: " + ", ".join(t for t, _ in terms[:6]) + ".")
        return lines
