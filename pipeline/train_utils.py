import torch
import json
import numpy as np
import evaluate
from torch.utils.data import Dataset

# ============ LABELS ============
LABEL_LIST = [
    "O",
    "B-VENDOR_NAME", "I-VENDOR_NAME", "B-INVOICE_NUM", "I-INVOICE_NUM", "B-INVOICE_DATE", "I-INVOICE_DATE",
    "B-ITEM_NAME", "I-ITEM_NAME", "B-ITEM_NUM", "I-ITEM_NUM", "B-ITEM_QTY", "I-ITEM_QTY",
    "B-UNIT_PRICE", "I-UNIT_PRICE", "B-ITEM_PRICE", "I-ITEM_PRICE", "B-ITEM_SUBTOTAL", "I-ITEM_SUBTOTAL",
    "B-ITEM_DISCOUNT", "I-ITEM_DISCOUNT", "B-SUBTOTAL", "I-SUBTOTAL", "B-DISCOUNT", "I-DISCOUNT",
    "B-TAX_PRICE", "I-TAX_PRICE", "B-TOTAL_PRICE", "I-TOTAL_PRICE", "B-TOTAL_QTY", "I-TOTAL_QTY",
]
label2id = {l: i for i, l in enumerate(LABEL_LIST)}
id2label = {i: l for i, l in enumerate(LABEL_LIST)}

# ============ DATA PROCESSING ============
def normalize_box(quad, width, height):
    xs = [quad['x1'], quad['x2'], quad['x3'], quad['x4']]
    ys = [quad['y1'], quad['y2'], quad['y3'], quad['y4']]
    box = [int(1000 * min(xs) / width), int(1000 * min(ys) / height), 
           int(1000 * max(xs) / width), int(1000 * max(ys) / height)]
    return [max(0, min(1000, v)) for v in box]

def category_to_label(category, is_first_word):
    c = category.lower()
    prefix = 'B-' if is_first_word else 'I-'
    if c == 'info.store_name': return prefix + 'VENDOR_NAME'
    if c == 'info.invoice_no': return prefix + 'INVOICE_NUM'
    if c == 'info.date': return prefix + 'INVOICE_DATE'
    if c in ('menu.nm', 'menu.sub_nm'): return prefix + 'ITEM_NAME'
    if c == 'menu.num': return prefix + 'ITEM_NUM'
    if c in ('menu.cnt', 'menu.sub_cnt'): return prefix + 'ITEM_QTY'
    if c in ('menu.unitprice', 'menu.sub_unitprice'): return prefix + 'UNIT_PRICE'
    if c in ('menu.price', 'menu.sub_price'): return prefix + 'ITEM_PRICE'
    if c == 'menu.itemsubtotal': return prefix + 'ITEM_SUBTOTAL'
    if c == 'menu.discountprice': return prefix + 'ITEM_DISCOUNT'
    if c == 'sub_total.subtotal_price': return prefix + 'SUBTOTAL'
    if c == 'sub_total.discount_price': return prefix + 'DISCOUNT'
    if c == 'sub_total.tax_price': return prefix + 'TAX_PRICE'
    if c == 'total.total_price': return prefix + 'TOTAL_PRICE'
    if c == 'total.menuqty_cnt': return prefix + 'TOTAL_QTY'
    return 'O'

def prepare_sample(sample):
    raw_gt = sample['ground_truth']
    gt = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
    valid_lines = gt.get('valid_line', [])
    image = sample['image']
    w, h = image.size
    words, boxes, labels = [], [], []
    
    for line in valid_lines:
        category = line.get('category', 'O')
        for i, word_info in enumerate(line.get('words', [])):
            text = word_info.get('text', '').strip()
            quad = word_info.get('quad', {})
            if not text or not quad: continue
            words.append(text)
            boxes.append(normalize_box(quad, w, h))
            labels.append(label2id.get(category_to_label(category, is_first_word=(i == 0)), 0))
    return words, boxes, labels

# ============ DATASET CLASS ============
class CORDDataset(Dataset):
    def __init__(self, hf_split, processor, max_length=512):
        self.data = hf_split
        self.processor = processor
        self.max_length = max_length
        
    def __len__(self): 
        return len(self.data)
        
    def __getitem__(self, idx):
        sample = self.data[idx]
        words, boxes, labels = prepare_sample(sample)
        # Fallback jika data kosong
        if not words: 
            return self.__getitem__((idx + 1) % len(self.data))
            
        encoding = self.processor(
            sample['image'].convert('RGB'), words, boxes=boxes, word_labels=labels,
            max_length=self.max_length, padding='max_length', truncation=True, return_tensors='pt'
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}

# ============ EVALUATION METRICS ============
# Load seqeval di luar fungsi agar hanya dimuat sekali saat import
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