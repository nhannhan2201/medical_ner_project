"""
models/transformer_model.py
Custom Transformer Encoder–based NER model.
"""

import torch
import torch.nn as nn


class TransformerNER(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int,
                 ff_dim: int, num_layers: int, num_labels: int,
                 pad_idx: int, max_len: int):
        super().__init__()
        self.num_labels = num_labels
        self.token_embedding    = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.position_embedding = nn.Embedding(max_len, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=ff_dim, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.encoder    = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(embed_dim, num_labels)

    def forward(self, input_ids, attention_mask):
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.encoder(x, src_key_padding_mask=(attention_mask == 0))
        return self.classifier(x)           # (B, L, num_labels)
