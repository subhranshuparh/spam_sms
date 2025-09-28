import streamlit as st
import pickle
import string
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator

# -------- Preprocessing function --------
def transform_text(text):
    # Lowercase
    text = text.lower()

    # Remove non-alphanumeric characters
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # Tokenize by splitting on spaces
    words = text.split()

    # Remove stopwords
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]

    # Optional: simple stemming (just remove common suffixes)
    suffixes = ['ing', 'ly', 'ed', 's', 'es']
    stemmed = []
    for w in words:
        for suf in suffixes:
            if w.endswith(suf) and len(w) > len(suf) + 2:
                w = w[:-len(suf)]
                break
        stemmed.append(w)

    return " ".join(stemmed)


# -------- Load trained model and vectorizer --------
tfidf: TfidfVectorizer = pickle.load(open('vect.pkl', 'rb'))
model: BaseEstimator = pickle.load(open('modelmnb.pkl', 'rb'))


# -------- Streamlit UI --------
st.title("📩 Email / SMS Spam Classifier")

input_sms = st.text_area("Enter your message here:")

if st.button("Predict"):
    if not input_sms.strip():
        st.warning("Please enter some text first!")
    else:
        # 1. Preprocess
        transformed_sms = transform_text(input_sms)

        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms])

        # 3. Predict
        result = model.predict(vector_input)[0]

        # 4. Show Result
        if result == 1:
            st.error("🚨 Spam")
        else:
            st.success("✅ Not Spam")
