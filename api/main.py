"""
Sentiment Analysis NLP API — FastAPI
Endpoints: /analyze, /batch-analyze, /model-info, /health
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.predict import predict, batch_predict
import json

app = FastAPI(
    title="Sentiment Analysis NLP API",
    description="PyTorch BiLSTM + TF-IDF powered text sentiment analysis (positive/negative/neutral)",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class TextIn(BaseModel):
    text:  str  = Field(..., min_length=3, max_length=2000, example="This product is absolutely amazing!")
    model: str  = Field("lstm", example="lstm", description="'lstm' or 'baseline'")

class BatchIn(BaseModel):
    texts: List[str] = Field(..., max_items=50)
    model: str       = Field("lstm")

class SentimentOut(BaseModel):
    text:            str
    sentiment:       str
    confidence:      float
    confidence_pct:  str
    emoji:           str
    probabilities:   dict
    model_used:      str

@app.get("/")
def root():
    return {"api": "Sentiment Analysis NLP API", "version": "1.0.0", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/analyze", response_model=SentimentOut)
def analyze(body: TextIn):
    """Analyze sentiment of a single text."""
    try:
        return predict(body.text, body.model)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/batch-analyze")
def batch_analyze(body: BatchIn):
    """Analyze sentiment of up to 50 texts at once."""
    try:
        return {"results": batch_predict(body.texts, body.model), "count": len(body.texts)}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/model-info")
def model_info():
    try:
        with open('models/metrics.json') as f: return json.load(f)
    except: return {"message": "Run src/train.py first"}

@app.get("/examples")
def examples():
    return {
        "positive": ["This product is absolutely outstanding! Best purchase ever.",
                     "Incredible quality and super fast delivery. Highly recommend!"],
        "negative": ["Terrible product, broke after two days. Complete waste of money.",
                     "Very disappointed. Nothing like what was advertised."],
        "neutral":  ["It is okay, does the job. Nothing special really.",
                     "Average product. Met basic expectations, nothing more."],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)
