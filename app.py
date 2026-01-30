import streamlit as st
import pickle
from tensorflow.keras.models import load_model

model = load_model("url_model.h5")
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Malicious URL Detection System")

url = st.text_input("Enter URL")

if st.button("Check URL"):

    vec = vectorizer.transform([url]).toarray()

    prediction = model.predict(vec)[0][0]

    if prediction > 0.5:
        st.error("Malicious URL Detected")
    else:
        st.success("Safe URL")
