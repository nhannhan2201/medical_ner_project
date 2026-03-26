"""
train_bert.py
Fine-tune BERT (d4data/biomedical-ner-all) trên MACCROBAT2020.

Chạy:
    python train_bert.py
"""

import os, random, json
import numpy as np
import torch
import evaluate
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)

from utils import parse_brat_dir, build_label_mapping, save_results

# ── Config ──────────────────────────────────────────────
DATA_DIR    = "MACCROBAT2020"
MODEL_NAME  = "d4data/biomedical-ner-all"
SEED        = 42
EPOCHS      = 10
BATCH_SIZE  = 8
LR          = 1e-4
MAX_LEN     = 512
RESULT_PATH = "results/bert_results.json"

# ── Reproducibility ──────────────────────────────────────
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ── Data ─────────────────────────────────────────────────
dataset_items, unique_labels = parse_brat_dir(DATA_DIR)
label_list, label2id, id2label = build_label_mapping(unique_labels)
print(f"Documents: {len(dataset_items)} | Labels: {len(label_list)}")

# ── Tokenizer & Encoding ─────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def tokenize_and_align(items):
    encoded = []
    for text, entities in items:
        char_labels = ["O"] * len(text)
        for ent in entities:
            for i in range(ent["start"], min(ent["end"], len(text))):
                char_labels[i] = f"B-{ent['label']}" if i == ent["start"] else f"I-{ent['label']}"

        enc = tokenizer(text, truncation=True, max_length=MAX_LEN,
                        return_offsets_mapping=True, return_special_tokens_mask=True)
        labels = []
        for (start, end), is_special in zip(enc["offset_mapping"], enc["special_tokens_mask"]):
            if is_special:
                labels.append(-100)
                continue
            ci = start
            while ci < end and ci < len(text) and text[ci].isspace():
                ci += 1
            if ci < end and ci < len(text):
                labels.append(label2id.get(char_labels[ci], label2id["O"]))
            else:
                labels.append(label2id["O"])

        encoded.append({
            "input_ids":      enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels":         labels,
        })
    return encoded

encoded_data = tokenize_and_align(dataset_items)
hf_dataset   = Dataset.from_list(encoded_data)
splits       = hf_dataset.train_test_split(test_size=0.2, seed=SEED)
train_dataset = splits["train"]
eval_dataset  = splits["test"]
print(f"Train: {len(train_dataset)} | Eval: {len(eval_dataset)}")

# ── Model ─────────────────────────────────────────────────
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_list),
    label2id=label2id,
    id2label=id2label,
    ignore_mismatched_sizes=True,
)

# ── Metrics ───────────────────────────────────────────────
seqeval = evaluate.load("seqeval")

def compute_metrics(p):
    preds  = np.argmax(p.predictions, axis=2)
    labels = p.label_ids

    true_preds  = [[label_list[pp] for pp, ll in zip(pr, lr) if ll != -100]
                   for pr, lr in zip(preds, labels)]
    true_labels = [[label_list[ll] for pp, ll in zip(pr, lr) if ll != -100]
                   for pr, lr in zip(preds, labels)]

    res = seqeval.compute(predictions=true_preds, references=true_labels, zero_division=0)
    return {
        "precision": res["overall_precision"],
        "recall":    res["overall_recall"],
        "f1":        res["overall_f1"],
        "accuracy":  res["overall_accuracy"],
    }

# ── Training ──────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./results/bert_checkpoints",
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    weight_decay=0.01,
    optim="adamw_torch",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()

# ── Evaluate ──────────────────────────────────────────────
eval_results = trainer.evaluate()
print(eval_results)

# Lưu history từ log_history của trainer
log_history = trainer.state.log_history
eval_logs   = [e for e in log_history if "eval_f1" in e]

results = {
    "model": "BERT",
    "base_model": MODEL_NAME,
    "epochs": EPOCHS,
    "final_eval_loss":     eval_results.get("eval_loss"),
    "final_eval_f1":       eval_results.get("eval_f1"),
    "final_eval_precision":eval_results.get("eval_precision"),
    "final_eval_recall":   eval_results.get("eval_recall"),
    "final_eval_accuracy": eval_results.get("eval_accuracy"),
    "eval_history": eval_logs,
}
save_results(results, RESULT_PATH)
print("Done!")

# ── Inference ─────────────────────────────────────────────
ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
sample_text = ("A 48-year-old female presented with vaginal bleeding and abnormal Pap smears. "
               "Upon diagnosis of invasive non-keratinizing SCC of the cervix, "
               "she underwent a radical hysterectomy.")
print("\n── Inference sample ──")
for res in ner_pipeline(sample_text):
    print(f"  {res['word']:<30} | {res['entity_group']} ({res['score']:.2f})")
