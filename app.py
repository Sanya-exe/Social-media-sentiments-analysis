import streamlit as st
import pandas as pd
import plotly.express as px
from utils.preprocessing import clean_text
from utils.predictor import load_pipeline, predict_emotion
from utils.visualizer import generate_wordcloud

# ---------------------------------------
# PAGE CONFIG
# ---------------------------------------

st.set_page_config(
    page_title="PulseSense AI",
    page_icon="🧠",
    layout="wide"
)

# ---------------------------------------
# CUSTOM STYLE
# ---------------------------------------

with open("assets/style.css") as css:
    st.markdown(f"<style>{css.read()}</style>", unsafe_allow_html=True)

# ---------------------------------------
# LOAD MODEL
# ---------------------------------------

model, vectorizer = load_pipeline()

# ---------------------------------------
# HERO SECTION
# ---------------------------------------

st.markdown("""
<div class='hero'>
    <h1>🧠 PulseSense AI</h1>
    <p>Advanced Emotion & Sentiment Intelligence Engine</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------
# SIDEBAR
# ---------------------------------------

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Live Prediction",
        "Batch Analyzer",
        "Insights Dashboard",
        "About"
    ]
)

# =======================================
# LIVE PREDICTION
# =======================================

if menu == "Live Prediction":

    st.subheader("Real-Time Sentiment Detection")

    user_text = st.text_area(
        "Enter text",
        placeholder="Type your message here..."
    )

    if st.button("Analyze Emotion"):

        sentiment, confidence = predict_emotion(
            user_text,
            model,
            vectorizer
        )

        col1, col2 = st.columns([2, 1])

        with col1:

            if sentiment == "Positive":
                st.success(f"Positive Sentiment Detected")

            elif sentiment == "Negative":
                st.error(f"Negative Sentiment Detected")

            else:
                st.warning(f"Neutral Sentiment Detected")

            st.progress(float(confidence))

        with col2:
            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

# =======================================
# BATCH ANALYZER
# =======================================

elif menu == "Batch Analyzer":

    st.subheader("CSV Sentiment Scanner")

    uploaded = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded:

        df = pd.read_csv(uploaded)

        text_col = st.selectbox(
            "Select Text Column",
            df.columns
        )

        if st.button("Run Analysis"):

            sentiments = []
            scores = []

            for text in df[text_col]:

                sentiment, score = predict_emotion(
                    str(text),
                    model,
                    vectorizer
                )

                sentiments.append(sentiment)
                scores.append(score)

            df["Sentiment"] = sentiments
            df["Confidence"] = scores

            st.dataframe(df)

            csv = df.to_csv(index=False)

            st.download_button(
                "Download Results",
                csv,
                "analysis.csv",
                "text/csv"
            )

# =======================================
# DASHBOARD
# =======================================

elif menu == "Insights Dashboard":

    st.subheader("Analytics Dashboard")

    sample_data = pd.DataFrame({
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Count": [120, 55, 80]
    })

    fig = px.pie(
        sample_data,
        values="Count",
        names="Sentiment",
        hole=0.5
    )

    st.plotly_chart(fig, use_container_width=True)

    generate_wordcloud()

# =======================================
# ABOUT
# =======================================

else:

    st.subheader("About PulseSense AI")

    st.markdown("""
    PulseSense AI is a modern NLP-based sentiment intelligence platform
    designed to classify emotions from social media content using
    Machine Learning and Natural Language Processing.

    ### Core Technologies
    - Scikit-learn
    - Streamlit
    - TF-IDF Vectorization
    - NLP Preprocessing
    - Logistic Regression

    ### Features
    - Real-time sentiment analysis
    - Batch prediction engine
    - Interactive dashboards
    - Visual analytics
    - Exportable reports
    """)

