# 🏥 Medical NER — So sánh BiLSTM · Transformer · BERT

**Dataset:** [MACCROBAT2020](https://figshare.com/articles/dataset/MACCROBAT2018/9764942)  
**Task:** Named Entity Recognition (NER) trên văn bản y tế (BRAT format)

---

## 📁 Cấu trúc project

```
medical-ner-project/
│
├── models/
│   ├── lstm_model.py          # BiLSTMNER class
│   └── transformer_model.py   # TransformerNER class
│
├── utils/
│   ├── dataset.py             # Load data, encode, DataLoader
│   └── metrics.py             # evaluate_model, save/load results
│
├── train_lstm.py              # Train BiLSTM → results/lstm_results.json
├── train_transformer.py       # Train Transformer → results/transformer_results.json
├── train_bert.py              # Fine-tune BERT → results/bert_results.json
│
├── compare_models.ipynb       # ⭐ Notebook so sánh kết quả 3 model
├── results/                   # Chứa .json + biểu đồ sau khi train
└── README.md
```

---

## 🚀 Hướng dẫn chạy

### Bước 1 — Cài dependencies
```bash
pip install torch tokenizers transformers datasets evaluate seqeval accelerate matplotlib pandas
```

### Bước 2 — Download dataset
```bash
curl -L -o maccrobat2020.zip https://ndownloader.figshare.com/files/21489405
unzip -q maccrobat2020.zip -d MACCROBAT2020
```

### Bước 3 — Train từng model
```bash
python train_lstm.py
python train_transformer.py
python train_bert.py
```

Mỗi script sẽ lưu kết quả vào thư mục `results/`.

### Bước 4 — So sánh kết quả
Mở `compare_models.ipynb` và chạy toàn bộ cells.

---

## 🤖 Thông tin các Model

| Model | Kiến trúc | Tokenizer | Epochs | Optimizer |
|-------|-----------|-----------|--------|-----------|
| **BiLSTM** | Bidirectional LSTM | Custom WordLevel | 20 | Adam (lr=1e-3) |
| **Transformer** | Custom Encoder (2 layers, 4 heads) | Custom WordLevel | 20 | Adam (lr=5e-3) |
| **BERT** | d4data/biomedical-ner-all (pretrained) | AutoTokenizer | 10 | AdamW (lr=1e-4) |

---

## 📊 Metrics được ghi lại

- **BiLSTM & Transformer**: Train Loss, Eval Loss, Eval Token Accuracy (mỗi epoch)
- **BERT**: Eval Loss, Precision, Recall, F1 (seqeval), Accuracy (mỗi epoch)
