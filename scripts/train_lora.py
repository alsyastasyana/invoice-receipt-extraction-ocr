import torch
import sys
import os
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType

# Tambahkan root directory ke sys.path agar bisa import dari folder pipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pipeline.train_utils import LABEL_LIST, label2id, id2label, CORDDataset

# ============ CONFIG ============
MODEL_NAME = "microsoft/layoutlmv3-base"
OUTPUT_DIR = "./layoutlmv3-cord-lora"
BATCH_SIZE = 2
GRAD_ACCUM = 8
EPOCHS = 6
LR = 5e-5  # <-- Diperbaiki dari 1e-3

# Load metric seqeval untuk perhitungan F1
seqeval = evaluate.load('seqeval')

def compute_metrics(p):
    logits, labels = p
    predictions = np.argmax(logits, axis=2)

    true_labels = [
        [id2label[l] for l in label_row if l != -100]
        for label_row in labels
    ]
    true_preds = [
        [id2label[pred] for pred, lbl in zip(pred_row, label_row) if lbl != -100]
        for pred_row, label_row in zip(predictions, labels)
    ]

    result = seqeval.compute(predictions=true_preds, references=true_labels)
    return {
        'precision': result['overall_precision'],
        'recall': result['overall_recall'],
        'f1': result['overall_f1'],
    }

def main():
    print("Memuat Processor & Dataset...")
    processor = LayoutLMv3Processor.from_pretrained(MODEL_NAME, apply_ocr=False)
    dataset = load_dataset("naver-clova-ix/cord-v2")
    
    train_dataset = CORDDataset(dataset['train'], processor)
    val_dataset = CORDDataset(dataset['validation'], processor)

    print("Memuat Model & LoRA...")    
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABEL_LIST), id2label=id2label, label2id=label2id
    )
    
    lora_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS, r=8, lora_alpha=16,
        target_modules=["query", "value"], lora_dropout=0.1, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',   # Sekarang aman karena compute_metrics sudah ada
        greater_is_better=True,
        fp16=False,                   # <-- Dimatikan
        bf16=False,                   # <-- Dimatikan
        learning_rate=LR,
        warmup_ratio=0.1,
        logging_steps=20,
        report_to='none',
    )
    
    trainer = Trainer(
        model=model, 
        args=args, 
        train_dataset=train_dataset, 
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics  # <-- Tambahan penting
    )
    
    print("Memulai Training Penuh...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"✅ Training selesai! Model disimpan di {OUTPUT_DIR}")

if __name__ == "__main__":
    main()