"""
utils/metrics.py
Hàm đánh giá dùng chung cho LSTM và Transformer.
BERT dùng seqeval thông qua HuggingFace Trainer (xem train_bert.py).
"""

import torch
import json
import os


def evaluate_model(model, loader, loss_fn, device, num_labels: int):
    """
    Trả về (avg_loss, accuracy) trên loader.
    Dùng cho LSTM và Transformer (không dùng attention_mask).
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)

            # TransformerNER cần attention_mask, BiLSTM không cần
            if "attention_mask" in batch:
                logits = model(input_ids, batch["attention_mask"].to(device))
            else:
                logits = model(input_ids)

            loss = loss_fn(logits.reshape(-1, num_labels), labels.reshape(-1))
            total_loss += loss.item()

            preds = logits.argmax(-1)
            mask  = labels != -100
            correct += ((preds == labels) & mask).sum().item()
            total   += mask.sum().item()

    return total_loss / len(loader), correct / total if total > 0 else 0.0


def save_results(results: dict, path: str):
    """Lưu kết quả ra file JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {path}")


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
