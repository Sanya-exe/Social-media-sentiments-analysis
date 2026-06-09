
# utils/visualizer.py

import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud


def generate_wordcloud(text_data=None):
    """
    Generate and display word cloud visualization
    """

    sample_text = """
    artificial intelligence machine learning sentiment analysis
    positive negative neutral social media emotion prediction
    data science nlp deep learning analytics dashboard
    """

    text = text_data if text_data else sample_text

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        colormap="viridis"
    ).generate(text)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")

    st.pyplot(fig)


def sentiment_bar_chart(dataframe):
    """
    Create sentiment distribution bar chart
    """

    sentiment_counts = dataframe["Sentiment"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))

    sentiment_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Sentiment Distribution")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")

    st.pyplot(fig)


def confidence_histogram(dataframe):
    """
    Plot confidence score histogram
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    dataframe["Confidence"].hist(
        bins=20,
        ax=ax
    )

    ax.set_title("Confidence Score Distribution")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
