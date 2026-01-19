import streamlit as st
import requests

st.set_page_config(page_title="AI Ticket Assistant", page_icon="🤖")

st.title("🤖 AI Ticket Assistant")
st.write("Enter your support ticket and get category + AI reply.")

ticket_text = st.text_area("Enter Ticket", height=150)

if st.button("Predict & Respond"):
    if ticket_text.strip() == "":
        st.warning("Please enter a ticket.")
    else:
        res = requests.post("http://127.0.0.1:8000/predict", json={"ticket": ticket_text})
        output = res.json()

        st.success("✅ Prediction Done")
        st.write("### 📌 Category:")
        st.code(output["category"])

        st.write("### 💬 Suggested Reply:")
        st.text(output["reply"])
