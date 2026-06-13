import streamlit as st
import pickle

model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Email Spam Detection")
message = st.text_area("Enter your email message:")

if st.button("Check"):
    data = vectorizer.transform([message])
    prediction = model.predict(data)[0]

    if prediction == "spam":
        st.error("This is SPAM")
    else:
        st.success("This is NOT Spam")