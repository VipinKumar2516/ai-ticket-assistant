import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Sample dataset (you can expand this later)
data = [
    ("I forgot my password, how to reset it?", "ACCOUNT_ACCESS"),
    ("Password reset not working", "ACCOUNT_ACCESS"),
    ("Can't login password incorrect", "ACCOUNT_ACCESS"),
    ("Login failed due to wrong password", "ACCOUNT_ACCESS"),
    ("How to change password?", "ACCOUNT_ACCESS"),
    ("Account locked please help", "ACCOUNT_ACCESS"),
    ("How to see my leave balance?", "HR_LEAVE"),
    ("Where can I check leave balance?", "HR_LEAVE"),
    ("How many leaves do I have remaining?", "HR_LEAVE"),
    ("Leave balance not visible", "HR_LEAVE"),
    ("How to apply leave?", "HR_LEAVE"),
    ("I want to check remaining leaves", "HR_LEAVE"),
]

df = pd.DataFrame(data, columns=["text", "label"])

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
acc = model.score(X_test, y_test)
print("Model accuracy:", acc)

joblib.dump(model, "ticket_model.pkl")
print("✅ Model saved as ticket_model.pkl")
