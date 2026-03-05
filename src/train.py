"""
Training pipeline:
  1. TF-IDF + Logistic Regression baseline
  2. BiLSTM (PyTorch) with early stopping
Run: python src/train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch, torch.nn as nn
import numpy as np, pickle, json
from torch.utils.data import DataLoader, random_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score, f1_score
from src.preprocess import load_csv, build_vocab, ReviewDataset, clean_text, LABEL_MAP, IDX_LABEL
from src.model import BiLSTMSentiment

DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_LEN  = 64
BATCH    = 32
EPOCHS   = 15
LR       = 1e-3
EMBED    = 128
HIDDEN   = 256
LAYERS   = 2
DROPOUT  = 0.4

def train_baseline(texts, labels):
    print("\n── Baseline: TF-IDF + Logistic Regression ──")
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True)
    cleaned = [clean_text(t) for t in texts]
    X = vec.fit_transform(cleaned)
    split = int(len(labels)*0.8)
    clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    clf.fit(X[:split], labels[:split])
    preds = clf.predict(X[split:])
    acc = accuracy_score(labels[split:], preds)
    f1  = f1_score(labels[split:], preds, average='weighted')
    print(f"  Accuracy: {acc:.4f} | F1: {f1:.4f}")
    print(classification_report(labels[split:], preds, target_names=list(IDX_LABEL.values())))
    os.makedirs('models', exist_ok=True)
    with open('models/tfidf_vec.pkl','wb') as f: pickle.dump(vec, f)
    with open('models/baseline_clf.pkl','wb') as f: pickle.dump(clf, f)
    return {'model':'TF-IDF + LR','accuracy':round(acc,4),'f1':round(f1,4)}

def train_lstm(texts, labels, vocab):
    print(f"\n── BiLSTM (PyTorch) on {DEVICE} ──")
    dataset = ReviewDataset(texts, labels, vocab, MAX_LEN)
    n_val   = max(int(len(dataset)*0.2), 1)
    train_ds, val_ds = random_split(dataset, [len(dataset)-n_val, n_val])
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH)

    model = BiLSTMSentiment(len(vocab), EMBED, HIDDEN, LAYERS, 3, DROPOUT).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit  = nn.CrossEntropyLoss()

    best_val_acc, patience, wait = 0, 3, 0
    for epoch in range(1, EPOCHS+1):
        model.train(); total_loss = 0
        for X, y in train_dl:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(X), y)
            loss.backward(); opt.step(); total_loss += loss.item()
        sched.step()

        model.eval(); correct = 0
        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(DEVICE), y.to(DEVICE)
                correct += (model(X).argmax(1) == y).sum().item()
        val_acc = correct / len(val_ds)
        print(f"  Epoch {epoch:2d}/{EPOCHS} | Loss: {total_loss/len(train_dl):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc; wait = 0
            torch.save(model.state_dict(), 'models/bilstm.pt')
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"\n  Best Val Accuracy: {best_val_acc:.4f}")
    return {'model':'BiLSTM','accuracy':round(best_val_acc,4),'vocab_size':len(vocab)}

def train():
    print("Loading data...")
    texts, labels = load_csv('data/reviews.csv')
    vocab = build_vocab(texts, max_vocab=8000)
    os.makedirs('models', exist_ok=True)
    with open('models/vocab.pkl','wb') as f: pickle.dump(vocab, f)
    print(f"  Samples: {len(texts)} | Vocab: {len(vocab)} | Device: {DEVICE}")

    b_metrics = train_baseline(texts, labels)
    l_metrics = train_lstm(texts, labels, vocab)

    # Save config
    cfg = {'max_len':MAX_LEN,'embed':EMBED,'hidden':HIDDEN,'layers':LAYERS,
           'dropout':DROPOUT,'vocab_size':len(vocab),'num_classes':3,'labels':IDX_LABEL}
    with open('models/config.json','w') as f: json.dump(cfg, f, indent=2)
    with open('models/metrics.json','w') as f:
        json.dump({'baseline':b_metrics,'deep_learning':l_metrics}, f, indent=2)

    print("\n✅ Training complete. Models saved to models/")

if __name__ == '__main__': train()
