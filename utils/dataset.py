"""
utils/dataset.py
Dùng chung cho LSTM, Transformer, và BERT.
"""

import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────
# 1. Parse BRAT annotation format
# ─────────────────────────────────────────────

def parse_brat_dir(data_dir: str):
    """Đọc toàn bộ file .txt + .ann trong data_dir theo định dạng BRAT."""
    items, unique_labels = [], set()

    for txt_path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        ann_path = txt_path.replace(".txt", ".ann")
        text = open(txt_path, encoding="utf-8").read()
        entities = []

        for line in open(ann_path, encoding="utf-8"):
            if not line.startswith("T"):
                continue
            parts = line.rstrip().split("\t")
            if len(parts) != 3 or ";" in parts[1]:
                continue
            label, start, end = parts[1].split()
            entities.append({"label": label, "start": int(start), "end": int(end)})
            unique_labels.add(label)

        entities.sort(key=lambda x: x["start"])
        items.append((text, entities))

    return items, unique_labels


# ─────────────────────────────────────────────
# 2. Train / Eval split
# ─────────────────────────────────────────────

def split_items(items, test_size: float = 0.2, seed: int = 42):
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    cut = int(len(idx) * (1 - test_size))
    train_items = [items[i] for i in idx[:cut]]
    eval_items  = [items[i] for i in idx[cut:]]
    return train_items, eval_items


# ─────────────────────────────────────────────
# 3. Label mapping
# ─────────────────────────────────────────────

def build_label_mapping(unique_labels):
    """BIO tagging: O, B-<label>, I-<label>"""
    label_list = ["O"]
    for label in sorted(unique_labels):
        label_list += [f"B-{label}", f"I-{label}"]
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label  = {i: l for l, i in label2id.items()}
    return label_list, label2id, id2label


# ─────────────────────────────────────────────
# 4. Token-level label alignment (cho LSTM & Transformer)
# ─────────────────────────────────────────────

def get_token_tag(token_start: int, token_end: int, entities: list) -> str:
    for ent in entities:
        if token_end <= ent["start"] or token_start >= ent["end"]:
            continue
        return f"B-{ent['label']}" if token_start == ent["start"] else f"I-{ent['label']}"
    return "O"


def encode_dataset(items, tokenizer, label2id: dict, max_len: int):
    """Encode dataset cho LSTM / Transformer (dùng custom tokenizer)."""
    encoded = []
    for text, entities in items:
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        labels = []
        for (start, end), is_special in zip(enc["offset_mapping"], enc["special_tokens_mask"]):
            if is_special:
                labels.append(-100)
            else:
                labels.append(label2id[get_token_tag(start, end, entities)])

        encoded.append({
            "text": text,
            "input_ids": enc["input_ids"],
            "attention_mask": enc.get("attention_mask", [1] * len(enc["input_ids"])),
            "labels": labels,
        })
    return encoded


# ─────────────────────────────────────────────
# 5. PyTorch Dataset & DataLoader
# ─────────────────────────────────────────────

class NERDataset(Dataset):
    def __init__(self, encoded_examples, use_attention_mask: bool = True):
        self.data = encoded_examples
        self.use_attention_mask = use_attention_mask

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        out = {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "labels":    torch.tensor(item["labels"],    dtype=torch.long),
        }
        if self.use_attention_mask:
            out["attention_mask"] = torch.tensor(item["attention_mask"], dtype=torch.long)
        return out


def make_loaders(train_encoded, eval_encoded, batch_size: int = 4,
                 use_attention_mask: bool = True):
    train_ds = NERDataset(train_encoded, use_attention_mask)
    eval_ds  = NERDataset(eval_encoded,  use_attention_mask)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader  = DataLoader(eval_ds,  batch_size=batch_size, shuffle=False)
    return train_loader, eval_loader
