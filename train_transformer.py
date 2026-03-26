"""
train_transformer.py
Train custom Transformer Encoder NER trên dataset MACCROBAT2020.

Chạy:
    python train_transformer.py
"""

import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast

from models import TransformerNER
from utils import (
    parse_brat_dir, split_items, build_label_mapping,
    encode_dataset, make_loaders, evaluate_model, save_results,
)

# ── Config ──────────────────────────────────────────────
DATA_DIR    = "MACCROBAT2020"
SEED        = 42
EPOCHS      = 20
BATCH_SIZE  = 4
EMBED_DIM   = 128
NUM_HEADS   = 4
FF_DIM      = 256
NUM_LAYERS  = 2
LR          = 5e-3
RESULT_PATH = "results/transformer_results.json"

# ── Reproducibility ──────────────────────────────────────
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Data ─────────────────────────────────────────────────
dataset_items, unique_labels = parse_brat_dir(DATA_DIR)
train_items, eval_items = split_items(dataset_items, test_size=0.2, seed=SEED)
label_list, label2id, id2label = build_label_mapping(unique_labels)
print(f"Train: {len(train_items)} | Eval: {len(eval_items)} | Labels: {len(label_list)}")

# ── Tokenizer ────────────────────────────────────────────
corpus = [text for text, _ in train_items]
base_tok = Tokenizer(WordLevel(unk_token="[UNK]"))
base_tok.pre_tokenizer = Whitespace()
base_tok.train_from_iterator(corpus, WordLevelTrainer(special_tokens=["[PAD]", "[UNK]"]))
tokenizer = PreTrainedTokenizerFast(tokenizer_object=base_tok, pad_token="[PAD]", unk_token="[UNK]")
MAX_LEN = min(512, max(len(tokenizer(t)["input_ids"]) for t, _ in train_items))
print(f"Vocab: {tokenizer.vocab_size} | MAX_LEN: {MAX_LEN}")

# ── Dataset / Loaders ────────────────────────────────────
train_enc = encode_dataset(train_items, tokenizer, label2id, MAX_LEN)
eval_enc  = encode_dataset(eval_items,  tokenizer, label2id, MAX_LEN)
train_loader, eval_loader = make_loaders(train_enc, eval_enc, BATCH_SIZE, use_attention_mask=True)

# ── Model ─────────────────────────────────────────────────
model = TransformerNER(
    vocab_size=tokenizer.vocab_size,
    embed_dim=EMBED_DIM, num_heads=NUM_HEADS,
    ff_dim=FF_DIM, num_layers=NUM_LAYERS,
    num_labels=len(label_list),
    pad_idx=tokenizer.pad_token_id,
    max_len=MAX_LEN,
).to(device)

loss_fn   = nn.CrossEntropyLoss(ignore_index=-100)
optimizer = optim.Adam(model.parameters(), lr=LR)

# ── Training loop ─────────────────────────────────────────
history = {"train_loss": [], "eval_loss": [], "eval_acc": []}

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        input_ids    = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels       = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss   = loss_fn(logits.reshape(-1, len(label_list)), labels.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    eval_loss, eval_acc = evaluate_model(model, eval_loader, loss_fn, device, len(label_list))

    history["train_loss"].append(round(train_loss, 4))
    history["eval_loss"].append(round(eval_loss, 4))
    history["eval_acc"].append(round(eval_acc * 100, 2))

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
          f"Eval Loss: {eval_loss:.4f} | Eval Acc: {eval_acc*100:.2f}%")

# ── Save results ──────────────────────────────────────────
results = {
    "model": "Transformer",
    "epochs": EPOCHS,
    "final_eval_loss": history["eval_loss"][-1],
    "final_eval_acc":  history["eval_acc"][-1],
    "history": history,
}
save_results(results, RESULT_PATH)
torch.save(model.state_dict(), "results/transformer_model.pt")
print("Done!")

# ── Quick inference test ──────────────────────────────────
sample = ("A 45-year-old male presented with chest pain and shortness of breath. "
          "CT scan revealed a lung tumor and the patient received chemotherapy.")
enc = tokenizer(sample, return_tensors="pt", padding="max_length",
                truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
model.eval()
with torch.no_grad():
    pred_ids = model(
        enc["input_ids"].to(device),
        enc["attention_mask"].to(device)
    ).argmax(-1)[0].cpu().tolist()
print("\n── Inference sample ──")
for pid, (s, e) in zip(pred_ids, enc["offset_mapping"][0].tolist()):
    if (s, e) != (0, 0):
        print(f"  {sample[s:e]:<25} -> {id2label[pid]}")
