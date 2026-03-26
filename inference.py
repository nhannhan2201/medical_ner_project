"""
inference.py
Script chạy test (inference) trực tiếp trên Terminal cho 3 models: BiLSTM, Transformer, BERT.
"""

import os
import glob
import torch

from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast

# Import custom modules từ project của bạn
from models import BiLSTMNER, TransformerNER
from utils import parse_brat_dir, split_items, build_label_mapping

# ── Cấu hình cơ bản ──
DATA_DIR = "MACCROBAT2020"
MAX_LEN_CUSTOM = 512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_environment():
    print(f"[*] Đang sử dụng thiết bị: {device}")
    print("[*] Đang khôi phục bộ từ vựng và nhãn từ dataset...")
    
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu '{DATA_DIR}'. Cần có dataset để khôi phục vocab.")
        
    dataset_items, unique_labels = parse_brat_dir(DATA_DIR)
    train_items, _ = split_items(dataset_items, test_size=0.2, seed=42)
    label_list, label2id, id2label = build_label_mapping(unique_labels)
    
    corpus = [text for text, _ in train_items]
    base_tok = Tokenizer(WordLevel(unk_token="[UNK]"))
    base_tok.pre_tokenizer = Whitespace()
    base_tok.train_from_iterator(corpus, WordLevelTrainer(special_tokens=["[PAD]", "[UNK]"]))
    custom_tokenizer = PreTrainedTokenizerFast(tokenizer_object=base_tok, pad_token="[PAD]", unk_token="[UNK]")
    
    global MAX_LEN
    MAX_LEN = min(MAX_LEN_CUSTOM, max(len(custom_tokenizer(t)["input_ids"]) for t, _ in train_items))
    print(f"[+] Hoàn tất! Vocab size: {custom_tokenizer.vocab_size} | Số lượng nhãn: {len(label_list)}\n")
    
    return custom_tokenizer, label_list, label2id, id2label

def load_bilstm(custom_tokenizer, label_list):
    model = BiLSTMNER(
        vocab_size=custom_tokenizer.vocab_size, 
        embed_dim=128, hidden_dim=256, 
        num_labels=len(label_list), pad_idx=custom_tokenizer.pad_token_id
    ).to(device)
    model.load_state_dict(torch.load("results/lstm_model.pt", map_location=device))
    model.eval()
    return model

def load_transformer(custom_tokenizer, label_list):
    model = TransformerNER(
        vocab_size=custom_tokenizer.vocab_size, 
        embed_dim=128, num_heads=4, ff_dim=256, num_layers=2, 
        num_labels=len(label_list), pad_idx=custom_tokenizer.pad_token_id, max_len=MAX_LEN
    ).to(device)
    model.load_state_dict(torch.load("results/transformer_model.pt", map_location=device))
    model.eval()
    return model

def main():
    try:
        custom_tokenizer, label_list, label2id, id2label = setup_environment()
    except Exception as e:
        print(f"Lỗi khởi tạo: {e}")
        return

    while True:
        print("-" * 50)
        print("CHỌN MODEL ĐỂ CHẠY TEST:")
        print("1. BiLSTM")
        print("2. Transformer")
        print("3. BERT")
        print("0. Thoát")
        
        choice = input("Nhập lựa chọn của bạn (0-3): ").strip()
        
        if choice == '0':
            print("Tạm biệt!")
            break
        elif choice not in ['1', '2', '3']:
            print("Lựa chọn không hợp lệ. Vui lòng thử lại.")
            continue
            
        text = input("\nNhập đoạn văn bản y tế tiếng Anh: ").strip()
        if not text:
            print("Văn bản trống, vui lòng thử lại.")
            continue
            
        print("\n⏳ Đang phân tích...")
        
        try:
            if choice == '1':
                model = load_bilstm(custom_tokenizer, label_list)
                enc = custom_tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
                with torch.no_grad():
                    pred_ids = model(enc["input_ids"].to(device)).argmax(-1)[0].cpu().tolist()
                
                print(f"\n[KẾT QUẢ - BILSTM]")
                for pid, (s, e) in zip(pred_ids, enc["offset_mapping"][0].tolist()):
                    if (s, e) != (0, 0) and id2label[pid] != "O":
                        print(f"  {text[s:e]:<25} -> {id2label[pid]}")
                        
            elif choice == '2':
                model = load_transformer(custom_tokenizer, label_list)
                enc = custom_tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
                with torch.no_grad():
                    pred_ids = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).argmax(-1)[0].cpu().tolist()
                
                print(f"\n[KẾT QUẢ - TRANSFORMER]")
                for pid, (s, e) in zip(pred_ids, enc["offset_mapping"][0].tolist()):
                    if (s, e) != (0, 0) and id2label[pid] != "O":
                        print(f"  {text[s:e]:<25} -> {id2label[pid]}")
                        
            elif choice == '3':
                checkpoint_dirs = glob.glob("results/bert_checkpoints/checkpoint-*")
                if not checkpoint_dirs:
                    print("❌ Không tìm thấy checkpoint của BERT trong thư mục results/bert_checkpoints/")
                    continue
                latest_checkpoint = max(checkpoint_dirs, key=os.path.getmtime)
                
                tokenizer_bert = AutoTokenizer.from_pretrained("d4data/biomedical-ner-all", use_fast=True)
                model_bert = AutoModelForTokenClassification.from_pretrained(latest_checkpoint)
                ner_pipeline = pipeline("ner", model=model_bert, tokenizer=tokenizer_bert, aggregation_strategy="simple", device=0 if torch.cuda.is_available() else -1)
                
                results = ner_pipeline(text)
                print(f"\n[KẾT QUẢ - BERT] (Weights: {os.path.basename(latest_checkpoint)})")
                if not results:
                    print("  Không tìm thấy thực thể y tế nào.")
                else:
                    for res in results:
                        print(f"  {res['word']:<25} -> {res['entity_group']} (Score: {res['score']:.2f})")
                        
        except Exception as e:
            print(f"❌ Có lỗi xảy ra trong quá trình chạy model: {e}")

if __name__ == "__main__":
    main()