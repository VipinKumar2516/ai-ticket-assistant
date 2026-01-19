# AI Ticket Assistant 🤖

This project is an AI-based ticket classification + auto-response system.
It classifies IT/HR support tickets into categories and returns a suggested reply.

## Features
- Ticket classification using TF-IDF + Logistic Regression
- Categories: ACCOUNT_ACCESS, HR_LEAVE
- Auto-response generation
- REST API using FastAPI
- UI using Streamlit

## Setup

1- Train model
python train_model.py
2- Run backend API
uvicorn api:app --reload
3- Run Streamlit UI
streamlit run app.py
