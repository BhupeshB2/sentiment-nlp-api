"""
Inference module — uses BiLSTM (primary) with TF-IDF baseline fallback.
"""
import torch, pickle, json, os
import torch.nn.functional as F
from src.preprocess import encode, clean_text, IDX_LABEL
from src.model import BiLSTMSentiment

_lstm, _vocab, _cfg, _vec, _clf = None, None, None, None, None

def _load():
    global _lstm, _vocab, _cfg, _vec, _clf
    if _cfg is not None: return
    with open('models/config.json') as f: _cfg = json.load(f)
    with open('models/vocab.pkl','rb') as f: _vocab = pickle.load(f)
    with open('models/tfidf_vec.pkl','rb') as f: _vec = pickle.load(f)
    with open('models/baseline_clf.pkl','rb') as f: _clf = pickle.load(f)
    _lstm = BiLSTMSentiment(_cfg['vocab_size'],_cfg['embed'],_cfg['hidden'],
                             _cfg['layers'],_cfg['num_classes'],_cfg['dropout'])
    _lstm.load_state_dict(torch.load('models/bilstm.pt', map_location='cpu'))
    _lstm.eval()

def predict(text: str, model: str = 'lstm') -> dict:
    _load()
    cleaned = clean_text(text)

    if model == 'lstm':
        ids = torch.tensor([encode(text, _vocab, _cfg['max_len'])], dtype=torch.long)
        with torch.no_grad():
            logits = _lstm(ids)
            probs  = F.softmax(logits, dim=1)[0]
        idx = probs.argmax().item()
        confidence = probs[idx].item()
        all_probs  = {IDX_LABEL[i]: round(probs[i].item(), 4) for i in range(3)}
    else:  # baseline
        X = _vec.transform([cleaned])
        idx = _clf.predict(X)[0]
        proba = _clf.predict_proba(X)[0]
        confidence = proba[idx]
        all_probs  = {IDX_LABEL[i]: round(proba[i], 4) for i in range(3)}

    sentiment  = IDX_LABEL[int(idx)]
    emoji_map  = {'positive':'😊','neutral':'😐','negative':'😠'}
    return {
        'text':       text,
        'sentiment':  sentiment,
        'confidence': round(float(confidence), 4),
        'confidence_pct': f"{confidence*100:.1f}%",
        'emoji':      emoji_map[sentiment],
        'probabilities': all_probs,
        'model_used': model,
    }

def batch_predict(texts: list, model: str = 'lstm') -> list:
    return [predict(t, model) for t in texts]
