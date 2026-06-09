
import joblib
import numpy as np

from utils.preprocessing import clean_text

def load_pipeline():

    model = joblib.load("model/best_sentiment_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

    return model, vectorizer

def predict_emotion(text, model, vectorizer):

    cleaned = clean_text(text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = np.max(probabilities)

    return prediction, confidence

