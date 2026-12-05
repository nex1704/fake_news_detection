import streamlit as st
import joblib
import re
import os

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰"
)

st.title("Fake News Detection")

# Load saved models
@st.cache_resource
def load_files():
    folder = os.path.dirname(os.path.abspath(__file__))

    model = joblib.load(os.path.join(folder, "news_model.pkl"))
    tfidf = joblib.load(os.path.join(folder, "tfidf.pkl"))

    return model, tfidf

model, tfidf = load_files()


# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Enter news article
article = st.text_area(
    "Your article",
    placeholder="Paste your news article"
)

# Detect button
if st.button("Detect fake news"):

    if article.strip() == "":
        st.warning("Please enter a news article first")

    else:
        cleaned = clean_text(article)

        vector = tfidf.transform([cleaned])

        prediction = model.predict(vector)[0]

        if str(prediction).lower() in ["fake", "0"]:
            st.error("FAKE NEWS")

        elif str(prediction).lower() in ["real", "1"]:
            st.success("REAL NEWS")

        else:
            st.write("Prediction:", prediction)
