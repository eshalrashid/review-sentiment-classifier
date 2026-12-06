import re
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Review Sentiment Classifier", page_icon="👗")

STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not","no","nor","never","none","nothing","nobody","neither","cannot","against"}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.replace("can't", "cannot").replace("won't", "will not")
    for k, v in {"n't":" not","'re":" are","'ve":" have","'ll":" will","'d":" would","'m":" am"}.items():
        text = text.replace(k, v)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(t for t in text.split() if len(t) > 1 and t not in STOP_WORDS)

@st.cache_resource
def load():
    return joblib.load("best_model.pkl"), joblib.load("tfidf_vectorizer.pkl")

model, vectorizer = load()
EMOJI = {"Negative": "😞", "Neutral": "😐", "Positive": "😊"}
COLOR = {"Negative": "#d9534f", "Neutral": "#f0ad4e", "Positive": "#5cb85c"}

st.title("👗 Clothing Review Sentiment Classifier")
st.caption("Predicts whether a customer review is Negative, Neutral or Positive.")

text = st.text_area("Enter a customer review", height=150,
                    placeholder="e.g. The dress is beautiful but runs too small...")

if st.button("Predict", type="primary"):
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Please enter a review with some meaningful words.")
    else:
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        st.markdown(
            f"<div style='padding:16px;border-radius:10px;background:{COLOR[pred]}22;"
            f"border-left:6px solid {COLOR[pred]}'><h2 style='margin:0'>{EMOJI[pred]} {pred}</h2>"
            f"<p style='margin:4px 0 0'>Confidence: <b>{probs.max()*100:.1f}%</b></p></div>",
            unsafe_allow_html=True)
        st.subheader("Probability by class")
        st.bar_chart(pd.DataFrame({"Class": model.classes_, "Probability": probs}).set_index("Class"))
        with st.expander("Cleaned text used by the model"):
            st.code(cleaned)
