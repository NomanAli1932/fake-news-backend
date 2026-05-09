# main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import uvicorn

# Create FastAPI App
app = FastAPI(title="Fake News Detector API")

# Root Route
@app.get("/")
def home():
    return {"message": "Fake News Detector API is Running!"}

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model & Vectorizer
model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

print("✅ Model Loaded!")

# Request Schema
class NewsRequest(BaseModel):
    text: str

# Simple Fake News Keyword Detector
def is_likely_fake(text):
    text_lower = text.lower()

    strong_fake_words = [
        'breaking',
        'shocking',
        'viral',
        'bombshell',
        'just in',
        'alert',
        'miracle',
        'cure',
        'secret',
        'exclusive',
        'leaked',
        'whistleblower',
        'conspiracy',
        'coverup',
        '100%',
        'cures',
        'incredible'
    ]

    count = sum(1 for word in strong_fake_words if word in text_lower)

    return count >= 1

# Prediction Route
@app.post("/predict")
async def predict(request: NewsRequest):

    try:
        text = request.text.strip()

        if len(text) < 20:
            raise HTTPException(
                status_code=400,
                detail="Text too short"
            )

        # Strong Fake Detection
        if is_likely_fake(text):
            return {
                "prediction": "Fake",
                "confidence": 0.94
            }

        # Clean Text
        clean_text = ' '.join(text.lower().split())

        # Vectorize
        vectorized = vectorizer.transform([clean_text])

        # Predict
        probas = model.predict_proba(vectorized)[0]
        prediction_idx = model.predict(vectorized)[0]

        confidence = float(max(probas))

        prediction = "Real" if prediction_idx == 1 else "Fake"

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4)
        }

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Invalid request"
        )

# Run App
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)