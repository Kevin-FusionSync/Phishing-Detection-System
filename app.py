import json
from pathlib import Path

import pandas as pd
import streamlit as st

from phishing.awareness import GENERAL_TIPS, QUIZ
from phishing.scorer import HIGH_CUTOFF, LOW_CUTOFF, PhishingDetector
from phishing.storage import clear_history, load_history, save_result

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Phishing Detection & Awareness", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_detector():
    return PhishingDetector()


def show_level(level, score):
    message = f"**{level} risk** — score {score:.0%}"
    if level == "High":
        st.error(message)
    elif level == "Medium":
        st.warning(message)
    else:
        st.success(message)


def show_result(result):
    show_level(result.risk_level, result.risk_score)

    c1, c2, c3 = st.columns(3)
    c1.metric("Combined risk", f"{result.risk_score:.0%}")
    c2.metric("ML phishing probability", "n/a" if result.ml_probability is None else f"{result.ml_probability:.0%}")
    c3.metric("Rule-based score", f"{result.rule_score:.0%}")
    st.progress(min(max(result.risk_score, 0.0), 1.0))

    st.subheader("Why this result?")
    for line in result.explanation:
        st.write("• " + line)

    if result.indicators:
        st.subheader("Detected indicators")
        st.dataframe(
            pd.DataFrame([f.to_dict() for f in result.indicators]).rename(columns=str.title),
            width="stretch",
            hide_index=True,
        )

    if result.urls:
        st.subheader("Links found")
        st.dataframe(
            pd.DataFrame([
                {"URL": u.url, "Domain": u.domain, "Score": f"{u.score:.0%}", "Issues": ", ".join(f.name for f in u.findings) or "None"}
                for u in result.urls
            ]),
            width="stretch",
            hide_index=True,
        )

    if result.attachments:
        st.subheader("Attachments")
        st.dataframe(
            pd.DataFrame([
                {"File": a.name, "Type": a.kind.upper(), "Size": f"{a.size / 1024:.1f} KB",
                 "Pages": str(a.pages) if a.pages else "", "Risk": "Not scanned" if a.error else a.risk_level,
                 "Score": "" if a.error else f"{a.risk_score:.0%}",
                 "ML": "n/a" if a.ml_probability is None else f"{a.ml_probability:.0%}",
                 "Issues": a.error or ", ".join(f.name for f in a.findings) or "None"}
                for a in result.attachments
            ]),
            width="stretch",
            hide_index=True,
        )
        for a in result.attachments:
            if a.text.strip():
                with st.expander(f"Text found in {a.name}"):
                    st.text(a.text[:3000] + ("\n..." if len(a.text) > 3000 else ""))

    if result.top_terms:
        with st.expander("Words that influenced the classifier"):
            st.bar_chart(pd.DataFrame(result.top_terms, columns=["term", "weight"]).set_index("term"))

    left, right = st.columns(2)
    with left:
        st.subheader("Recommended actions")
        for action in result.actions:
            st.write("✔ " + action)
    with right:
        if result.tips:
            st.subheader("Awareness tips")
            for tip in result.tips:
                st.info(tip)


def analyze_page():
    st.title("🛡️ Phishing Risk Analyzer")
    st.caption("Paste a suspicious email, add its PDF or TXT attachments, or check a link to estimate its phishing risk.")

    detector = get_detector()
    if not detector.has_model:
        st.warning("No trained model found in models/. Results will use rule-based checks only. "
                   "Run `python -m phishing.train --data data/<dataset>.csv` first.")

    mode = st.radio("What do you want to check?", ["Email", "URL"], horizontal=True)
    if mode == "URL" and not detector.has_url_model:
        st.info("No URL model found in models/. Links are checked with rules only. "
                "Run `python -m phishing.train_url --data data/PhiUSIIL_Phishing_URL_Dataset.csv` to add it.")

    with st.form("analyze"):
        if mode == "Email":
            sender = st.text_input("Sender (optional)", placeholder="PayPal Support <support@paypa1-secure.com>")
            subject = st.text_input("Subject (optional)")
            body = st.text_area("Email body", height=250, placeholder="Paste the full email text here. Raw headers and HTML are fine.")
            files = st.file_uploader("Attachments (optional, PDF or TXT, up to 10 MB each)", type=["pdf", "txt"],
                                     accept_multiple_files=True)
            url = ""
        else:
            sender, subject, body, files = "", "", "", []
            url = st.text_input("URL", placeholder="http://example.com/login")
        submitted = st.form_submit_button("Analyze", type="primary")

    if not submitted:
        return
    files = files or []
    if not (body.strip() or url.strip() or subject.strip() or files):
        st.error("Please enter an email, add an attachment or enter a URL to analyze.")
        return

    attachments = [(f.name, f.getvalue()) for f in files]
    result = detector.analyze(text=body, url=url, sender=sender, subject=subject, attachments=attachments)
    save_result(result, mode, sender=sender, subject=subject, url=url, text=body)
    show_result(result)


def history_page():
    st.title("📜 Analysis History")
    df = load_history()
    if df.empty:
        st.info("No analyses yet.")
        return

    counts = df["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", len(df))
    c2.metric("Low", int(counts["Low"]))
    c3.metric("Medium", int(counts["Medium"]))
    c4.metric("High", int(counts["High"]))
    st.bar_chart(counts)

    level_filter = st.multiselect("Filter by risk level", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    view = df[df["risk_level"].isin(level_filter)]
    st.dataframe(view, width="stretch", hide_index=True)

    col_a, col_b = st.columns([1, 1])
    col_a.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"), "analysis_history.csv", "text/csv")
    if col_b.button("Clear history"):
        clear_history()
        st.rerun()


def awareness_page():
    st.title("🎓 Cybersecurity Awareness")
    st.write("Most successful attacks start with a convincing message. These habits make phishing much easier to spot.")

    cols = st.columns(2)
    for i, (title, text) in enumerate(GENERAL_TIPS):
        with cols[i % 2]:
            st.markdown(f"#### {title}")
            st.write(text)

    st.divider()
    st.subheader("Test yourself")
    with st.form("quiz"):
        answers = []
        for i, q in enumerate(QUIZ):
            answers.append(st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"q{i}"))
        done = st.form_submit_button("Check answers")

    if done:
        score = 0
        for q, given in zip(QUIZ, answers):
            if given == q["answer"]:
                score += 1
                st.success(f"✔ {q['question']}\n\n{q['explanation']}")
            else:
                st.error(f"✘ {q['question']}\n\nCorrect answer: **{q['answer']}**. {q['explanation']}")
        st.metric("Your score", f"{score} / {len(QUIZ)}")


def email_model_tab():
    metrics_file = REPORTS / "metrics.json"
    if not metrics_file.exists():
        st.info("No evaluation results yet. Train the model to generate reports/metrics.json.")
        return

    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    test = data["test"]

    st.caption(f"Dataset: {data['dataset']} — {data['rows']:,} emails "
               f"({data['class_counts']['phishing']:,} phishing / {data['class_counts']['legitimate']:,} legitimate)")
    st.caption(f"Split: train {data['split']['train']:,} · validation {data['split']['validation']:,} · "
               f"test {data['split']['test']:,} · best C = {data['best_c']}")

    cols = st.columns(5)
    for col, key, label in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"],
                               ["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"]):
        col.metric(label, f"{test[key]:.3f}")

    if "app_level" in data:
        app = data["app_level"]
        st.caption(f"The numbers above are for the text classifier alone at probability 0.5. As used in the app "
                   f"(classifier plus rule checks, Medium or High counts as phishing): accuracy {app['accuracy']:.3f}, "
                   f"precision {app['precision']:.3f}, recall {app['recall']:.3f}.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        image = REPORTS / "confusion_matrix.png"
        if image.exists():
            st.image(str(image))
        else:
            st.write(pd.DataFrame(test["confusion_matrix"], index=["Actual legit", "Actual phishing"],
                                  columns=["Pred legit", "Pred phishing"]))
    with right:
        st.subheader("Classification report")
        report = pd.DataFrame(test["report"]).T.round(3)
        st.dataframe(report, width="stretch")
        st.subheader("Validation F1 by C")
        st.line_chart(pd.Series({float(k): v for k, v in data["validation_f1"].items()}, name="F1"))

    st.subheader("Most informative terms")
    t1, t2 = st.columns(2)
    t1.write("**Phishing**")
    t1.dataframe(pd.DataFrame(data["top_features"]["phishing"], columns=["term", "weight"]), hide_index=True)
    t2.write("**Legitimate**")
    t2.dataframe(pd.DataFrame(data["top_features"]["legitimate"], columns=["term", "weight"]), hide_index=True)


def url_model_tab():
    metrics_file = REPORTS / "url_metrics.json"
    if not metrics_file.exists():
        st.info("No URL model results yet. Run `python -m phishing.train_url --data data/PhiUSIIL_Phishing_URL_Dataset.csv`.")
        return

    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    test = data["test_domains"]
    st.caption(f"Dataset: {data['dataset']}, {data['urls']:,} URLs from {data['domains']:,} domains "
               f"({data['class_counts']['phishing']:,} phishing / {data['class_counts']['legitimate']:,} legitimate)")
    st.caption(f"Split by domain: train {data['split']['train']:,} · validation {data['split']['validation']:,} · "
               f"test {data['split']['test']:,} · best C = {data['best_c']} · {data['known_domains']:,} known legitimate domains")

    st.subheader("Domain model on unseen domains")
    cols = st.columns(5)
    for col, key, label in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"],
                               ["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"]):
        col.metric(label, f"{test[key]:.3f}")
    st.caption(f"Fit check: train accuracy {data['train_accuracy']:.3f}, test accuracy {test['accuracy']:.3f}. "
               f"Speed: {data['ms_per_url']:.2f} ms per URL.")

    st.subheader("Full URL check on held-out URLs")
    names = {"rules_only": "Rules only", "ml_only": "URL model only (probability 0.5 or more)",
             "combined": f"Rules + {data['end_to_end_weight']} x URL model (as used in the app)"}
    table = pd.DataFrame([{"Method": names[k], **{m.title(): round(v[m], 3) for m in ["accuracy", "precision", "recall", "f1"]}}
                          for k, v in data["end_to_end"].items()])
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(f"{data['end_to_end_urls']:,} URLs whose domains were not used for training, at most "
               f"{data['end_to_end_per_domain']} per domain. For rules and the combined score, a URL counts as "
               "flagged when its risk level is Medium or High.")


def cross_source_tab():
    results_file = REPORTS / "cross_source.json"
    if not results_file.exists():
        st.info("No results yet. Run `python -m phishing.cross_source` with the individual source CSV files in data/.")
        return

    data = json.loads(results_file.read_text(encoding="utf-8"))
    st.write("The email model is trained on all sources except one and tested on the source it has never seen. "
             "This is a stricter test than the random split, because the model cannot rely on patterns that only "
             "exist inside one collection.")
    rows = pd.DataFrame(data["results"])
    st.bar_chart(rows.set_index("source")["accuracy"])
    view = rows.rename(columns={"source": "Held-out source", "emails": "Emails", "phishing": "Phishing",
                                "legitimate": "Legitimate", "accuracy": "Accuracy",
                                "phishing_caught": "Phishing caught", "legitimate_passed": "Legitimate passed"})
    st.dataframe(view.round(3), width="stretch", hide_index=True)


def simulated_tab():
    simulated = REPORTS / "simulated_results.csv"
    if not simulated.exists():
        st.info("No results yet. Run `python -m phishing.evaluate_samples`.")
        return
    sim = pd.read_csv(simulated)
    correct = (sim["expected"] == sim["predicted"]).mean()
    st.metric("Correctly classified", f"{correct:.0%}")
    st.dataframe(sim, width="stretch", hide_index=True)


def performance_page():
    st.title("📊 Model Performance")
    tabs = st.tabs(["Email model", "URL model", "Unseen sources", "Simulated emails"])
    with tabs[0]:
        email_model_tab()
    with tabs[1]:
        url_model_tab()
    with tabs[2]:
        cross_source_tab()
    with tabs[3]:
        simulated_tab()
    st.caption(f"Risk levels: Low < {LOW_CUTOFF:.0%} ≤ Medium < {HIGH_CUTOFF:.0%} ≤ High")


PAGES = {
    "Analyze": analyze_page,
    "History": history_page,
    "Awareness": awareness_page,
    "Model Performance": performance_page,
}

choice = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.divider()
st.sidebar.caption("AI-based Phishing Detection and Cybersecurity Awareness System")
PAGES[choice]()
