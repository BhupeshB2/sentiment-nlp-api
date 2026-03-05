"""
Sentiment Analysis Models:
1. TF-IDF + Logistic Regression (fast baseline)
2. Bidirectional LSTM (PyTorch deep learning model)
"""
import torch
import torch.nn as nn

class BiLSTMSentiment(nn.Module):
    """
    Bidirectional LSTM with attention for sentiment classification.
    Architecture: Embedding → BiLSTM → Attention → Dropout → FC
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 256, num_layers: int = 2,
                 num_classes: int = 3, dropout: float = 0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout   = nn.Dropout(dropout)
        self.fc        = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        emb  = self.dropout(self.embedding(x))          # (B, L, E)
        out, _ = self.lstm(emb)                          # (B, L, 2H)
        attn = torch.softmax(self.attention(out), dim=1) # (B, L, 1)
        ctx  = (out * attn).sum(dim=1)                  # (B, 2H)
        return self.fc(self.dropout(ctx))                # (B, C)
