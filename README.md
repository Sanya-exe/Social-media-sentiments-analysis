# PulseSense AI

A machine learning web app that detects emotions and sentiment from social media text. It classifies input as **Positive**, **Negative**, or **Neutral** using a pre-trained NLP model — no API keys required, runs fully offline.

---

## Features

- **Live Prediction** — type any text and get instant sentiment detection with a confidence score
- **Batch Analyzer** — upload a CSV file and analyze sentiment across multiple entries at once
- **Insights Dashboard** — visual breakdown of sentiment distribution with charts and word clouds

---

## Tech Stack

- [Streamlit](https://streamlit.io/) — web interface
- [scikit-learn](https://scikit-learn.org/) — machine learning model (Logistic Regression + TF-IDF)
- [NLTK](https://www.nltk.org/) — text preprocessing
- [Plotly](https://plotly.com/) — interactive charts
- [WordCloud](https://github.com/amueller/word_cloud) — word cloud generation
- [Pandas](https://pandas.pydata.org/) — data handling

---

## Project Structure

```
PulseSense-AI/
├── app.py                  # Main Streamlit app
├── requirements.txt        # Project dependencies
├── assets/
│   └── style.css           # Custom styling
├── model/
│   ├── best_sentiment_model.pkl   # Trained ML model
│   └── tfidf_vectorizer.pkl       # TF-IDF vectorizer
└── utils/
    ├── preprocessing.py    # Text cleaning and lemmatization
    ├── predictor.py        # Model loading and prediction
    └── visualizer.py       # Word cloud generation
```

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/Sanya-exe/Social-media-sentiments-analysis.git
cd Social-media-sentiments-analysis
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install streamlit numpy pandas scikit-learn nltk matplotlib seaborn wordcloud joblib plotly
```

**4. Download required NLTK data**
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## Run the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`
