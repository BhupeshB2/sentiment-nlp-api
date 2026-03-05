# 💬 Sentiment Analysis NLP API

> PyTorch BiLSTM with Attention + TF-IDF baseline — real-time text sentiment scoring via REST API

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%2B%20LSTM-8A2BE2?style=flat)]()

---

## 📌 Problem Statement

Understanding customer sentiment at scale is critical for e-commerce, support teams, and brand monitoring. This project delivers a production-ready sentiment API that classifies text as **positive**, **negative**, or **neutral** using two model tiers — a fast TF-IDF baseline and a deep BiLSTM with attention.

## 🧠 Model Architecture

### Model 1: TF-IDF + Logistic Regression (Baseline)
- Bi-gram TF-IDF vectorization (8,000 features)
- Logistic Regression with L2 regularization
- Fast inference, interpretable

### Model 2: Bidirectional LSTM with Attention (Champion)
```
Input Text → Tokenize → Embedding(128) →
BiLSTM(256, 2 layers) → Attention → Dropout(0.4) →
FC(128, ReLU) → FC(3) → Softmax → Sentiment
```
- Custom attention mechanism highlights key sentiment words
- Trained with AdamW + Cosine Annealing schedule
- Early stopping to prevent overfitting

## 📊 Performance

| Model | Accuracy | F1 (weighted) |
|-------|----------|--------------|
| TF-IDF + LR (Baseline) | ~87% | ~0.87 |
| **BiLSTM + Attention** | **~91%** | **~0.91** |

## 🗂️ Project Structure

```
sentiment-nlp-api/
├── data/
│   ├── generate_data.py     # Synthetic review dataset generator
│   └── reviews.csv          # Generated dataset
├── src/
│   ├── preprocess.py        # Tokenizer, vocabulary, dataset class
│   ├── model.py             # BiLSTM with attention (PyTorch)
│   ├── train.py             # Full training pipeline
│   └── predict.py           # Inference module (LSTM + baseline)
├── api/
│   └── main.py              # FastAPI REST API
├── models/                  # Saved model artifacts (after training)
│   ├── bilstm.pt
│   ├── vocab.pkl
│   ├── tfidf_vec.pkl
│   ├── baseline_clf.pkl
│   ├── config.json
│   └── metrics.json
├── notebooks/
│   └── NLP_Analysis.ipynb
├── requirements.txt
└── README.md
```

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python data/generate_data.py

# 3. Train models (BiLSTM + baseline)
python src/train.py

# 4. Start API
uvicorn api.main:app --reload --port 8002

# 5. Open interactive docs
open http://localhost:8002/docs
```

## 🔌 API Usage

```bash
# Single text analysis
curl -X POST http://localhost:8002/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely outstanding! Best purchase ever.", "model": "lstm"}'
```

**Response:**
```json
{
  "text": "This product is absolutely outstanding! Best purchase ever.",
  "sentiment": "positive",
  "confidence": 0.9421,
  "confidence_pct": "94.2%",
  "emoji": "😊",
  "probabilities": {
    "negative": 0.0112,
    "neutral": 0.0467,
    "positive": 0.9421
  },
  "model_used": "lstm"
}
```

```bash
# Batch analysis (up to 50 texts)
curl -X POST http://localhost:8002/batch-analyze \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Amazing!", "Terrible product.", "It is okay."], "model": "lstm"}'
```

## 🔑 Key NLP Techniques

1. **Text cleaning** — lowercase, punctuation removal, stopword filtering
2. **Custom tokenizer** — frequency-based vocabulary (8K tokens)
3. **Sequence padding** — fixed-length sequences (64 tokens)
4. **Bi-directional LSTM** — captures forward and backward context
5. **Attention mechanism** — weights important words higher
6. **TF-IDF** — term frequency-inverse document frequency baseline

---

**Author:** Bhupesh Bandi | [GitHub](https://github.com/BhupeshB2)
