from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="AI Ticket Assistant")

model = joblib.load("ticket_model.pkl")

# Response templates
RESPONSES = {
    "ACCOUNT_ACCESS": (
        "It looks like you are facing a login/password issue.\n"
        "✅ Suggested steps:\n"
        "1) Use 'Forgot Password' on login page\n"
        "2) Check Caps Lock / keyboard language\n"
        "3) Try resetting password\n"
        "4) If still not working, contact IT support"
    ),
    "HR_LEAVE": (
        "This looks like an HR leave query.\n"
        "✅ To check leave balance:\n"
        "1) Login to HR Portal\n"
        "2) Go to 'Leave' section\n"
        "3) Click 'Leave Balance'\n"
        "If you still can’t see it, contact HR."
    )
}

class TicketRequest(BaseModel):
    ticket: str

class TicketResponse(BaseModel):
    category: str
    reply: str

@app.get("/")
def home():
    return {"message": "AI Ticket Assistant API is running"}

@app.post("/predict", response_model=TicketResponse)
def predict_ticket(req: TicketRequest):
    prediction = model.predict([req.ticket])[0]
    reply = RESPONSES.get(prediction, "Sorry, I couldn't understand your issue.")
    return {"category": prediction, "reply": reply}
