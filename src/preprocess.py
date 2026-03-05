"""
NLP Preprocessing Pipeline
Tokenization, vocabulary building, stopword removal, sequence padding.
"""
import re, string, csv
from collections import Counter
import numpy as np
import torch
from torch.utils.data import Dataset

STOPWORDS = {'a','an','the','is','it','in','on','at','to','for','of','and',
             'or','but','i','my','your','we','our','this','that','was','are','be'}

LABEL_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}
IDX_LABEL = {0:'negative', 1:'neutral', 2:'positive'}

def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return ' '.join(tokens)

def build_vocab(texts, max_vocab=5000):
    all_words = []
    for t in texts:
        all_words.extend(clean_text(t).split())
    counts = Counter(all_words)
    vocab  = {'<PAD>': 0, '<UNK>': 1}
    for word, _ in counts.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    return vocab

def encode(text: str, vocab: dict, max_len: int = 64) -> list:
    tokens = clean_text(text).split()[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]
    ids += [0] * (max_len - len(ids))      # pad
    return ids

def load_csv(path='data/reviews.csv'):
    texts, labels = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            texts.append(row['text'])
            labels.append(LABEL_MAP[row['label']])
    return texts, labels

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=64):
        self.X = [torch.tensor(encode(t, vocab, max_len), dtype=torch.long) for t in texts]
        self.y = [torch.tensor(l, dtype=torch.long) for l in labels]
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]
