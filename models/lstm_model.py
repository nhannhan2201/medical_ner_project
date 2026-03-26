"""
models/lstm_model.py
BiLSTM-based NER model.
"""

import torch.nn as nn


class BiLSTMNER(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 num_labels: int, pad_idx: int):
        super().__init__()
        self.num_labels = num_labels
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids):
        x = self.embedding(input_ids)       # (B, L, embed_dim)
        x, _ = self.lstm(x)                 # (B, L, hidden*2)
        return self.classifier(x)           # (B, L, num_labels)
