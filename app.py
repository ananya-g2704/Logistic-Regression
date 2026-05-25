import streamlit as st
import joblib
import os


# PAGE CONFIG
st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)


# LOAD CSS
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()


# LOAD MODEL
model_path = "models/spam_model.pkl"

if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.error("Model file not found!")
    st.stop()


# TITLE
st.markdown(
    "<h1 class='main-title'>📧 Email Spam Detection</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Enter a message to classify it as Spam or Ham</p>",
    unsafe_allow_html=True
)


# TEXT INPUT
message = st.text_area("Enter Message")


# PREDICTION
# ---------------- PREDICTION ----------------
if st.button("Check Message"):

    spam_keywords = [
        "win",
        "bonus",
        "free",
        "claim",
        "reward",
        "click",
        "offer",
        "urgent",
        "money",
        "cash",
        "casino",
        "bet",
        "rajbet",
        "gambling",
        "wager"
    ]

    message_lower = message.lower()

    keyword_spam = any(
        word in message_lower
        for word in spam_keywords
    )

    # ML Prediction
    model_prediction = model.predict([message])[0]

    # Final Decision
    if model_prediction == 1 or keyword_spam:

        st.markdown(
            """
            <div class="spam-box">
                🚨 Spam Message Detected
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class="ham-box">
                ✅ Safe Message
            </div>
            """,
            unsafe_allow_html=True
        )