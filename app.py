import streamlit as st
import pandas as pd

from preprocessing import load_dataset, analyze_text_quality
from classification import ClaimClassifier

try:
    from summarization import EvidenceSummarizer
    SUMMARIZER_AVAILABLE = True
except Exception:
    SUMMARIZER_AVAILABLE = False

st.set_page_config(
    page_title="Veritas COVID-19 Evidence Review",
    page_icon="⚕️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.stApp {
    background: #F7F5F1;
}

.stApp, .stApp p, .stApp span, .stApp label, .stApp div,
.stMarkdown, .stMarkdown p, .stMarkdown li,
[data-testid="stExpander"] p, [data-testid="stExpander"] span {
    color: #2B3A42;
}

.block-container {
    padding-top: 2.2rem;
    max-width: 900px;
}

.brand-band {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 2px;
}

.brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 8px;
    background: #12293D;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #F7F5F1 !important;
    font-family: 'Source Serif 4', serif;
    font-weight: 700;
    font-size: 21px;
    flex-shrink: 0;
}

.main-title {
    font-family: 'Source Serif 4', serif;
    font-size: 32px;
    font-weight: 700;
    color: #12293D !important;
    line-height: 1.15;
    margin: 0;
}

.title-tag {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0E7C7B !important;
    margin: 0 0 2px 0;
}

.scope-strip {
    display: flex;
    gap: 28px;
    padding: 14px 0 22px 0;
    margin-bottom: 22px;
    border-bottom: 1px solid #E3DED4;
    flex-wrap: wrap;
}

.scope-item {
    font-size: 13px;
    color: #5B6B74 !important;
}

.scope-item b {
    color: #12293D !important;
    font-weight: 600;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #E3DED4;
    border-radius: 10px;
    padding: 26px;
    box-shadow: 0 1px 3px rgba(18, 41, 61, 0.06);
}

.panel-heading {
    font-family: 'Source Serif 4', serif;
    font-size: 17px;
    font-weight: 700;
    color: #12293D !important;
    margin: 0 0 14px 0;
}

.field-label {
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #12293D !important;
    margin-bottom: 6px;
}

.stTextArea textarea {
    background: #FBFAF7 !important;
    color: #2B3A42 !important;
    border: 1px solid #D7D0C2 !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

.stTextArea textarea:focus {
    border: 1px solid #0E7C7B !important;
    box-shadow: 0 0 0 1px #0E7C7B !important;
}

.stTextArea textarea::placeholder {
    color: #9AA5AB !important;
}

.stButton button {
    background: #12293D !important;
    color: #F7F5F1 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 11px 26px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: 0.02em;
    width: 100%;
}

.stButton button:hover {
    background: #0E7C7B !important;
}

.stButton button p {
    color: #F7F5F1 !important;
}

.results-heading {
    font-family: 'Source Serif 4', serif;
    font-size: 20px;
    font-weight: 700;
    color: #12293D !important;
    margin: 34px 0 14px 0;
}

.report-card {
    background: #FFFFFF;
    border: 1px solid #E3DED4;
    border-left: 5px solid #12293D;
    border-radius: 6px;
    padding: 24px 26px;
    margin-bottom: 18px;
}

.report-card.status-supported { border-left-color: #2E7D5B; }
.report-card.status-refuted { border-left-color: #B3261E; }
.report-card.status-neutral { border-left-color: #B8860B; }

.report-eyebrow {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #8A8071 !important;
    margin-bottom: 6px;
}

.report-label {
    font-family: 'Source Serif 4', serif;
    font-size: 28px;
    font-weight: 700;
    margin: 0;
}

.status-supported .report-label { color: #2E7D5B !important; }
.status-refuted .report-label { color: #B3261E !important; }
.status-neutral .report-label { color: #B8860B !important; }

.meter-track {
    width: 100%;
    height: 8px;
    background: #EDE9DF;
    border-radius: 4px;
    margin-top: 16px;
    overflow: hidden;
}

.meter-fill {
    height: 100%;
    border-radius: 4px;
}

.status-supported .meter-fill { background: #2E7D5B; }
.status-refuted .meter-fill { background: #B3261E; }
.status-neutral .meter-fill { background: #B8860B; }

.meter-caption {
    font-size: 13px;
    color: #5B6B74 !important;
    margin-top: 8px;
}

.summary-card {
    background: #FFFFFF;
    border: 1px solid #E3DED4;
    border-radius: 6px;
    padding: 22px 26px;
    margin-bottom: 18px;
}

.summary-eyebrow {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #0E7C7B !important;
    margin-bottom: 10px;
}

.summary-text {
    font-size: 14.5px;
    color: #2B3A42 !important;
    line-height: 1.65;
}

.source-list-heading {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #8A8071 !important;
    margin: 24px 0 12px 0;
}

.source-item {
    background: #FBFAF7;
    border: 1px solid #E3DED4;
    border-radius: 6px;
    padding: 16px 18px;
    margin-bottom: 10px;
}

.source-item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    gap: 12px;
}

.source-rank {
    font-size: 12px;
    color: #8A8071 !important;
    font-weight: 600;
}

.stance-badge {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 999px;
    flex-shrink: 0;
}

.stance-supported { background: rgba(46, 125, 91, 0.12); color: #2E7D5B !important; }
.stance-refuted { background: rgba(179, 38, 30, 0.12); color: #B3261E !important; }
.stance-neutral { background: rgba(184, 134, 11, 0.12); color: #B8860B !important; }

.source-text {
    font-size: 13.5px;
    color: #2B3A42 !important;
    line-height: 1.55;
    font-style: italic;
}

.source-meta {
    font-size: 11.5px;
    color: #8A8071 !important;
    margin-top: 8px;
}

.advisory-note {
    background: #FBF6E9;
    border: 1px solid #E9DBA8;
    border-radius: 6px;
    padding: 14px 18px;
    font-size: 13.5px;
    color: #6B5A20 !important;
    margin-bottom: 18px;
}

.disclaimer {
    font-size: 12px;
    color: #8A8071 !important;
    border-top: 1px solid #E3DED4;
    margin-top: 44px;
    padding-top: 16px;
    line-height: 1.5;
}

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E3DED4 !important;
    border-radius: 8px;
}

[data-testid="stExpander"] summary {
    color: #12293D !important;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


def confidence_meter(score: float):
    pct = round(score * 100, 1)
    if score >= 0.75:
        caption = f"High confidence result — {pct}% confidence"
    elif score >= 0.50:
        caption = f"Moderate confidence result — {pct}% confidence"
    else:
        caption = f"Low confidence — treat this result with caution ({pct}%)"
    return pct, caption


def stance_class(stance):
    if stance == "SUPPORTED":
        return "stance-supported", "Supports"
    elif stance == "REFUTED":
        return "stance-refuted", "Contradicts"
    else:
        return "stance-neutral", "Neutral"


@st.cache_resource
def load_system():
    train_df = load_dataset("data/healthver_train.csv")
    dev_df = load_dataset("data/healthver_dev.csv")

    full_train_df = pd.concat([train_df, dev_df], ignore_index=True)

    classifier = ClaimClassifier()
    classifier.fit(full_train_df)

    return classifier


@st.cache_resource
def load_summarizer():
    if not SUMMARIZER_AVAILABLE:
        return None
    try:
        return EvidenceSummarizer()
    except Exception:
        return None


st.markdown(
    """
    <div class="brand-band">
        <div class="brand-mark">V</div>
        <div>
            <div class="title-tag">Evidence Review</div>
            <div class="main-title">Veritas COVID-19 Evidence Review</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="scope-strip">
        <div class="scope-item"><b>Domain</b> &nbsp;COVID-19 &amp; public health</div>
        <div class="scope-item"><b>Method</b> &nbsp;Multi-document evidence review</div>
        <div class="scope-item"><b>Output</b> &nbsp;Verdict, summary, and cited sources</div>
    </div>
    """,
    unsafe_allow_html=True
)

with st.expander("About Veritas and usage guidelines"):
    st.markdown(
        "Veritas reviews a COVID-19 related statement by retrieving multiple "
        "relevant source passages on record, assessing each one individually, "
        "and combining them into an overall verdict. A plain-language summary "
        "of the evidence and the individual source passages are shown "
        "alongside the result."
    )
    st.markdown(
        "This tool is calibrated specifically for statements related to "
        "COVID-19 transmission, prevention, treatment, and vaccination. "
        "Statements outside that scope may return an unreliable result, "
        "which will be flagged."
    )
    st.markdown(
        "Veritas does not provide medical advice. Results should be "
        "treated as a starting point for further reading, not a "
        "substitute for guidance from a qualified healthcare professional "
        "or public health authority."
    )

with st.spinner("Preparing evidence review system..."):
    classifier = load_system()

summarizer = load_summarizer()

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown('<div class="panel-heading">Submit a Statement</div>', unsafe_allow_html=True)

st.markdown('<div class="field-label">Statement</div>', unsafe_allow_html=True)
claim = st.text_area(
    "Statement",
    placeholder="e.g. COVID-19 vaccines cause infertility.",
    height=110,
    label_visibility="collapsed"
)

verify_button = st.button("Review Statement")
st.markdown('</div>', unsafe_allow_html=True)


if verify_button:
    if claim.strip() == "":
        st.warning("Please enter a statement to review.")

    else:
        claim_quality = analyze_text_quality(claim)

        if claim_quality["is_gibberish"]:
            st.error(f"The statement could not be interpreted: {claim_quality['reason']} Please enter a valid statement.")

        else:
            with st.spinner("Retrieving and reviewing source documents..."):
                prediction = classifier.predict(claim=claim)

            ranked_evidence = prediction["ranked_evidence"]

            summary_text = None
            if summarizer is not None:
                with st.spinner("Summarizing evidence..."):
                    try:
                        summary_text = summarizer.summarize_evidence(
                            claim,
                            [item["evidence"] for item in ranked_evidence]
                        )
                    except Exception:
                        summary_text = None

            label = prediction["label"]
            confidence = prediction["confidence"]
            in_domain = prediction["in_domain"]

            if label == "SUPPORTED":
                status_class = "status-supported"
                display_label = "Supported"
            elif label == "REFUTED":
                status_class = "status-refuted"
                display_label = "Contradicted"
            else:
                status_class = "status-neutral"
                display_label = "Inconclusive"

            pct, caption = confidence_meter(confidence)

            st.markdown('<div class="results-heading">Review Result</div>', unsafe_allow_html=True)

            if not in_domain:
                status_class = "status-neutral"
                display_label = "Not Applicable"
                st.markdown(
                    '<div class="advisory-note">This statement falls outside the topics '
                    'this tool is calibrated for. No reliable verdict is available.</div>',
                    unsafe_allow_html=True
                )

            st.markdown(f"""
            <div class="report-card {status_class}">
                <div class="report-eyebrow">Verdict</div>
                <p class="report-label">{display_label}</p>
                <div class="meter-track">
                    <div class="meter-fill" style="width: {pct if in_domain else 0}%;"></div>
                </div>
                <div class="meter-caption">{caption if in_domain else "No reliable confidence score for this input"}</div>
            </div>
            """, unsafe_allow_html=True)

            if summary_text:
                st.markdown(f"""
                <div class="summary-card">
                    <div class="summary-eyebrow">Evidence Summary</div>
                    <div class="summary-text">{summary_text}</div>
                </div>
                """, unsafe_allow_html=True)
            elif not SUMMARIZER_AVAILABLE or summarizer is None:
                st.markdown(
                    '<div class="advisory-note">Evidence summarization is currently unavailable. '
                    'Individual source passages are listed below.</div>',
                    unsafe_allow_html=True
                )

            st.markdown(
                f'<div class="source-list-heading">Sources Reviewed ({len(ranked_evidence)})</div>',
                unsafe_allow_html=True
            )

            for idx, item in enumerate(ranked_evidence, start=1):
                badge_class, badge_text = stance_class(item["stance"])
                match_pct = round(item["retrieval_score"] * 100, 1)
                stance_pct = round(item["stance_confidence"] * 100, 1)

                st.markdown(f"""
                <div class="source-item">
                    <div class="source-item-top">
                        <span class="source-rank">Source {idx}</span>
                        <span class="stance-badge {badge_class}">{badge_text} &middot; {stance_pct}%</span>
                    </div>
                    <div class="source-text">&ldquo;{item['evidence']}&rdquo;</div>
                    <div class="source-meta">Relevance match: {match_pct}%</div>
                </div>
                """, unsafe_allow_html=True)

st.markdown(
    '<div class="disclaimer">Veritas provides an automated comparison between a statement '
    'and multiple matching source passages on record. It does not constitute medical advice '
    'and should not replace guidance from a qualified healthcare professional or public health authority.</div>',
    unsafe_allow_html=True
)