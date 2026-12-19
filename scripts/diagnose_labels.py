"""
Cek kualitas data training: berapa banyak valid_line dengan category
total/tax/subtotal yang words-nya TIDAK mengandung digit sama sekali.
Jika banyak, model memang belajar pola "header = nilai", yang menyebabkan
bug "TOTAL" diekstrak sebagai nilai total_price.

Jalankan: python scripts/diagnose_labels.py
"""
import json
import re
from collections import Counter
from datasets import load_dataset

TARGET = {
    "total.total_price",
    "sub_total.tax_price",
    "sub_total.subtotal_price",
    "sub_total.discount_price",
}


def main():
    print("Memuat CORD-v2 train...")
    ds = load_dataset("naver-clova-ix/cord-v2", split="train")

    counts = Counter()
    examples_bad = []

    for i, sample in enumerate(ds):
        gt = json.loads(sample['ground_truth'])
        for line in gt.get('valid_line', []):
            cat = line.get('category', '')
            if cat not in TARGET:
                continue
            words = [w.get('text', '') for w in line.get('words', [])]
            joined = " ".join(words)
            has_digit = bool(re.search(r'\d', joined))
            key = (cat, "has_digit" if has_digit else "NO_DIGIT")
            counts[key] += 1

            if not has_digit and len(examples_bad) < 15:
                examples_bad.append({"idx": i, "cat": cat, "words": words})

    print("\n=== DISTRIBUSI valid_line per kategori ===")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")

    print("\n=== 15 contoh valid_line TANPA digit (berpotensi misleading) ===")
    for e in examples_bad:
        print(f"  idx={e['idx']}  cat={e['cat']}  words={e['words']}")

    total_money = sum(v for k, v in counts.items() if k[1] == "has_digit")
    bad_money = sum(v for k, v in counts.items() if k[1] == "NO_DIGIT")
    if total_money + bad_money > 0:
        ratio = 100 * bad_money / (total_money + bad_money)
        print(f"\n=== RASIO LABEL MISLEADING: {bad_money} / {total_money + bad_money} = {ratio:.1f}% ===")
        if ratio > 5:
            print("⚠️  >5% label tanpa digit → hipotesis 'training data misleading' TERBUKTI.")
            print("   Perbaikan sejati butuh data cleaning + retrain.")
        else:
            print("✅ <5% → data training relatif bersih; bug 'TOTAL' lebih karena")
            print("   error prediksi model, bukan anotasi.")


if __name__ == "__main__":
    main()
    
    
    
    