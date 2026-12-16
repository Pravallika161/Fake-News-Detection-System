
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="TruthLens | Fake News Detector",
    page_icon="🔎",
    layout="wide"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #071426 0%, #10294b 55%, #0b1730 100%);
    color: #f8fafc;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #142d50, #2459a8, #3979ed);
    padding: 42px 25px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: 0 15px 40px rgba(0,0,0,0.25);
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 39px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #e0ecff;
    font-size: 16px;
}

.eyebrow {
    color: #93c5fd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.section-title {
    color: #f8fafc;
    font-size: 24px;
    font-weight: 700;
    margin: 12px 0;
}

.info-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
    padding: 22px;
    border-radius: 17px;
    min-height: 135px;
    margin-bottom: 14px;
}

.info-card h3 {
    color: #93c5fd;
    font-size: 14px;
    margin-bottom: 10px;
}

.info-card p {
    color: #f1f5f9;
    font-size: 15px;
}

.result-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #cbd5e1;
    font-size: 13px;
    letter-spacing: 2px;
}

.result-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
}

div[data-testid="stTextArea"] textarea {
    background-color: #f8fafc !important;
    color: #172554 !important;
    border: 2px solid #93c5fd !important;
    border-radius: 13px !important;
    font-size: 15px !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #2563eb);
    border: 1px solid #93c5fd;
    transform: translateY(-2px);
}

div[data-testid="stSidebar"] {
    background: #0a1930;
    border-right: 1px solid #263e60;
}

div[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

hr {
    border-color: rgba(255,255,255,0.15);
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px 5px;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.07);
    padding: 17px;
    border-radius: 13px;
    border: 1px solid rgba(255,255,255,0.12);
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    model = joblib.load("fake_news_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")

    return model, tfidf


model, tfidf = load_model()


# ---------------- NLTK STOPWORDS ----------------

@st.cache_resource
def load_stopwords():

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        downloaded = nltk.download("stopwords", quiet=True)

        if not downloaded:
            raise RuntimeError(
                "Unable to download NLTK stopwords. "
                "Please check the deployment dependencies."
            )

    return set(stopwords.words("english"))


stop_words = load_stopwords()
stemmer = PorterStemmer()


# ---------------- TEXT PREPROCESSING ----------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🔎 TruthLens")

    st.caption("INTELLIGENT NEWS ANALYSIS")

    st.divider()

    st.markdown("### 📌 About the Project")

    st.write(
        "TruthLens uses Natural Language Processing "
        "and Machine Learning to classify news articles "
        "as potentially fake or real."
    )

    st.divider()

    st.markdown("### 🤖 Technology")

    st.markdown("""
    - Python
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF Vectorization
    - Logistic Regression
    - Streamlit
    """)

    st.divider()

    st.markdown("### 📊 Model Performance")

    st.metric("Test Accuracy", "98.88%")

    st.caption("Measured on the held-out test dataset.")

    st.divider()

    st.caption("Project | Fake News Detection")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">

    <div class="eyebrow">
        AI-POWERED INFORMATION ANALYSIS
    </div>

    <h1>🔎 TruthLens</h1>

    <p>Fake News Detection System</p>

    <p>
        Analyze news articles with Machine Learning and NLP.
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------- INFORMATION CARDS ----------------

st.markdown(
    '<div class="section-title">⚡ System Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:

    st.markdown("""
    <div class="info-card">
        <h3>🧠 MACHINE LEARNING</h3>
        <p>Logistic Regression classification model.</p>
    </div>
    """, unsafe_allow_html=True)


with c2:

    st.markdown("""
    <div class="info-card">
        <h3>🔤 TEXT ANALYSIS</h3>
        <p>TF-IDF feature extraction and NLP preprocessing.</p>
    </div>
    """, unsafe_allow_html=True)


with c3:

    st.markdown("""
    <div class="info-card">
        <h3>📈 TEST ACCURACY</h3>
        <p>98.88% accuracy on the held-out test dataset.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- NEWS INPUT ----------------

st.markdown(
    '<div class="section-title">📰 Analyze Your News</div>',
    unsafe_allow_html=True
)

st.write(
    "Paste a complete news article below. "
    "For more meaningful analysis, enter at least 30 words."
)

news = st.text_area(
    "NEWS ARTICLE",
    height=200,
    placeholder="Paste your complete news article here..."
)

predict_button = st.button(
    "🔍  ANALYZE NEWS ARTICLE",
    use_container_width=True
)


# ---------------- PREDICTION ----------------

if predict_button:

    if not news.strip():

        st.warning("Please enter a news article first.")

    elif len(news.split()) < 30:

        st.warning(
            "⚠️ Your input is too short for reliable analysis."
        )

        st.info(
            "Please enter a complete news article containing "
            "at least 30 words. Short statements may be "
            "misclassified by this model."
        )

    else:

        cleaned_news = clean_text(news)

        if not cleaned_news.strip():

            st.warning(
                "Please enter meaningful English news text."
            )

        else:

            with st.spinner("Analyzing article using AI..."):

                news_vector = tfidf.transform([cleaned_news])

                prediction = model.predict(news_vector)[0]

                probabilities = model.predict_proba(news_vector)[0]

                confidence = max(probabilities) * 100

            st.divider()

            st.markdown(
                '<div class="section-title">📋 Analysis Results</div>',
                unsafe_allow_html=True
            )

            if prediction == 0:

                result = "⚠️ FAKE NEWS"

                st.error(
                    "⚠️ The model classified this article as FAKE NEWS."
                )

            else:

                result = "✅ REAL NEWS"

                st.success(
                    "✅ The model classified this article as REAL NEWS."
                )

            st.markdown(f"""
            <div class="result-card">

                <div class="result-label">
                    MODEL PREDICTION
                </div>

                <div class="result-value">
                    {result}
                </div>

            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

            with col2:

                st.metric(
                    "Classification",
                    "Fake" if prediction == 0 else "Real"
                )

            st.markdown("#### Confidence Indicator")

            st.progress(float(confidence / 100))

            st.caption(
                "This confidence score represents the model's "
                "predicted probability, not the probability that "
                "the article is factually true."
            )

            st.info(
                "TruthLens is a machine-learning text classifier, "
                "not an independent fact-checking system. "
                "Always verify important claims using reliable sources."
            )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div class="footer">

    <h3>🔎 TruthLens | Fake News Detection</h3>

    <p>
        Built with Python • Machine Learning • NLP • Streamlit
    </p>

    <p>
        Academic and Company Project Demonstration
    </p>

</div>
""", unsafe_allow_html=True)
