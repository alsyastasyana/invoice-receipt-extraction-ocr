"""
Eval harness v2 - tiga mode evaluasi untuk README yang jujur.
  Mode 1: ML only          (LayoutLMv3 murni, tanpa regex, tanpa LLM)
  Mode 2: ML + regex       (regex fallback untuk header)
  Mode 3: ML + regex + LLM (production path)

Jalankan:
  python eval/eval_harness_v2.py
  # atau per mode:
  python -c "from eval.eval_harness_v2 import run_single; run_single('ml')"
"""
import json
import time
import sys
import os
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
from datasets import Image as DatasetImage, load_dataset
from PIL import ImageOps
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pipeline.ocr_v2 import run_ocr
from pipeline.extraction import extract_entities_from_ocr
from pipeline.ultimate_ocr import _to_iso_date
from eval.metrics import evaluate_extraction, print_eval_report, ENTITY_FIELDS

HF_REPO = "davidpsb/layoutlmv3-cord-financial"
N_SAMPLES = 100
# Sesuaikan dengan default POST /extract dan pilihan awal UI.
OCR_CONFIG = {
    "use_preprocessing": True,
    "blur_size": 3,
    "use_clahe": True,
    "clip_limit": 2.0,
    "thresh_method": "otsu",
    "block_size": 11,
    "c_value": 2,
}


def parse_gt(sample):
    gt = json.loads(sample['ground_truth'])
    gp = gt.get('gt_parse', {})
    out = {f: None for f in ENTITY_FIELDS}

    if isinstance(gp.get('total'), dict):
        out['total_amount'] = gp['total'].get('total_price')
    if isinstance(gp.get('sub_total'), dict):
        sub = gp['sub_total']
        out['tax_amount'] = sub.get('tax_price')
        out['subtotal'] = sub.get('subtotal_price')
        out['discount'] = sub.get('discount_price')
    if isinstance(gp.get('info'), dict):
        out['store_name'] = gp['info'].get('store_name')
        out['date'] = gp['info'].get('date')
        out['invoice_number'] = gp['info'].get('invoice_no')
    return out


def _extract_prediction(r):
    """Mapping dari output extraction (header) ke schema eval (ENTITY_FIELDS)."""
    h = r.get("header", {}) if isinstance(r, dict) else {}
    date = h.get("receipt_date") or h.get("date") or h.get("invoice_date")
    return {
        "total_amount":   h.get("total_price"),
        "tax_amount":     h.get("tax_price"),
        "subtotal":       h.get("subtotal"),
        "discount":       h.get("discount"),
        "store_name":     h.get("store_name") or h.get("vendor_name"),
        "date":           _to_iso_date(date) if date else None,
        "invoice_number": h.get("invoice_number") or h.get("invoice_num"),
    }


def run_single(mode_key, n_samples=N_SAMPLES, dataset_path=None):
    modes = {
        'ml':           ("ML only",           False, False),
        'ml+regex':     ("ML + regex",         True,  False),
        'ml+regex+llm': ("ML + regex + LLM",   True,  True),
    }
    if mode_key not in modes:
        raise ValueError(f"mode_key harus salah satu dari {list(modes.keys())}")

    label, use_regex, use_llm_gate = modes[mode_key]
    print(f"\n\n{'=' * 70}")
    print(f"##### MODE: {label}  (use_regex={use_regex}, use_llm_gate={use_llm_gate}) #####")
    print(f"{'=' * 70}")

    if dataset_path:
        ds = load_dataset('parquet', data_files={'test': dataset_path}, split='test')
        ds = ds.cast_column('image', DatasetImage())
    else:
        ds = load_dataset('naver-clova-ix/cord-v2', split='test')
    if not 1 <= n_samples <= len(ds):
        raise ValueError(f"Jumlah sampel harus antara 1 dan {len(ds)}.")
    ds = ds.select(range(n_samples))
    gts = [parse_gt(s) for s in ds]

    preds, lats = [], []
    for i, s in enumerate(ds):
        img = ImageOps.exif_transpose(s['image']).convert('RGB')
        t0 = time.perf_counter()
        ocr = run_ocr(img, **OCR_CONFIG)
        r = extract_entities_from_ocr(
            ocr_result=ocr, image=img, ml_repo=HF_REPO,
            use_regex=use_regex, use_llm_gate=use_llm_gate,
        )
        if "error" in r:
            raise RuntimeError(f"Ekstraksi sampel {i + 1} gagal: {r['error']}")
        lats.append((time.perf_counter() - t0) * 1000)
        preds.append(_extract_prediction(r))
        if (i + 1) % 10 == 0:
            print(f"  progress: {i+1}/{n_samples}")

    res = evaluate_extraction(preds, gts)
    print_eval_report(res, label=f"{label} (N={n_samples})")
    print(f"\nLatency — median: {np.median(lats):.1f} ms  |  p95: {np.percentile(lats, 95):.1f} ms")

    os.makedirs('eval/results', exist_ok=True)
    out_path = f"eval/results/results_{mode_key.replace('+', '_').replace(' ', '_')}.json"
    with open(out_path, "w") as f:
        json.dump({
            "mode": label, "n": n_samples,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "naver-clova-ix/cord-v2",
            "split": "test",
            "dataset_path": dataset_path,
            "model": HF_REPO,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "ocr": "pipeline.ocr_v2",
            "ocr_config": OCR_CONFIG,
            "use_regex": use_regex,
            "use_llm_gate": use_llm_gate,
            "versions": {name: version(name) for name in ("torch", "transformers", "python-doctr", "datasets")},
            "metrics": res,
            "latency_median_ms": float(np.median(lats)),
            "latency_p95_ms":    float(np.percentile(lats, 95)),
        }, f, indent=2)
    print(f"\n✅ Hasil disimpan di {out_path}")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['ml', 'ml+regex', 'ml+regex+llm', 'all'],
                        default='all')
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    parser.add_argument("--dataset-path", help="File Parquet lokal split test CORD-v2 (opsional).")
    args = parser.parse_args()

    if args.mode == 'all':
        for key in ['ml', 'ml+regex']:               # mode 1 & 2 dulu (tanpa LLM API cost)
            run_single(key, n_samples=args.n, dataset_path=args.dataset_path)
        print("\n\n>>> Mode 3 (LLM) akan memanggil API Groq untuk setiap kegagalan ML.")
        print(">>> Jalankan manual jika ingin mengukur: python eval/eval_harness_v2.py --mode ml+regex+llm")
    else:
        run_single(args.mode, n_samples=args.n, dataset_path=args.dataset_path)


if __name__ == "__main__":
    main()
