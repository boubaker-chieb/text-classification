from fastapi import FastAPI, HTTPException
from app.model import TextClassifier
from app.schemas import TextRequest, PredictionResponse

app = FastAPI(
    title="Text Classification API",
    description="Simple NLP text classifier MVP",
    version="1.0"
)

classifier = TextClassifier()

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: TextRequest):
    try:
        result = classifier.predict(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
