# eval/metrics.py
"""
Metrik evaluasi untuk ekstraksi struk/invoice.
Menggantikan token_f1 lama yang menggelembungkan skor (both_null = 1.0).
"""
import re
from collections import defaultdict

ENTITY_FIELDS = [
    "total_amount", "tax_amount", "subtotal", "discount",
    "store_name", "date", "invoice_number",
]
AMOUNT_FIELDS = {"total_amount", "tax_amount", "subtotal", "discount"}
    
def normalize_amount(value):
    if value is None:
        return None
    raw = str(value)
    # ← Cek digit di teks ASLI dulu (sebelum O→0 mengubah "TOTAL" → "T0TAL")
    if not any(c.isdigit() for c in raw):
        return None
    s = raw.replace("I", "1").replace("l", "1").replace("O", "0")
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)
    s = re.sub(r"[^\d\.,]", "", s)
    if not s:
        return None
    if "." in s and "," in s:
        if s.rfind(".") < s.rfind(","):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            s = s.replace(".", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None    
    




def field_score(pred, gold, field):
    """
    Klasifikasi satu field ke salah satu kategori:
      correct            - prediksi tepat
      wrong_value        - nilai beda (misal pred 50.000 vs GT 60.000)
      wrong_label_token  - prediksi kata sampah (misal "TOTAL", bukan angka)
      missed             - GT ada, model tidak memprediksi SAMA SEKALI
      extra              - GT kosong, model memprediksi sesuatu (false positive)
      both_null          - GT kosong & model kosong (tidak dihitung)
    """
    if field in AMOUNT_FIELDS:
        p, g = normalize_amount(pred), normalize_amount(gold)
    else:
        p = pred.strip() if isinstance(pred, str) and pred.strip() else pred
        g = gold.strip() if isinstance(gold, str) and gold.strip() else gold

    if g is None and p is None:
        return "both_null"
    if g is None:
        return "extra"
    if p is None:
        # ← BEDAKAN: prediksi ada tapi bukan angka = wrong_label_token
        #   (untuk field uang saja; untuk store_name pred "TOTAL" itu wrong_value biasa)
        if (field in AMOUNT_FIELDS
                and isinstance(pred, str) and pred.strip()
                and not any(c.isdigit() for c in pred)):
            return "wrong_label_token"
        return "missed"

    if field in AMOUNT_FIELDS:
        return "correct" if p == g else "wrong_value"
    return "correct" if str(p).lower() == str(g).lower() else "wrong_value"



def evaluate_extraction(preds, gts, fields=None):
    """
    Hitung precision/recall/F1 per field dengan error taxonomy.
    Return dict: {field: {counts, n_gt_present, precision, recall, f1}}
    """
    if len(preds) != len(gts):
        raise ValueError("Jumlah prediksi dan anotasi harus sama.")
    fields = fields or ENTITY_FIELDS
    result = {}
    for f in fields:
        counts = defaultdict(int)
        for pred, gt in zip(preds, gts):
            counts[field_score(pred.get(f), gt.get(f), f)] += 1

        tp = counts["correct"]
        fp = counts["wrong_value"] + counts["wrong_label_token"] + counts["extra"]
        # Exact match: nilai salah menghasilkan satu FP dan satu FN.
        fn = counts["missed"] + counts["wrong_value"] + counts["wrong_label_token"]

        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0

        result[f] = {
            "counts": dict(counts),
            "n_gt_present": tp + fn,
            "precision": p,
            "recall": r,
            "f1": f1,
        }
    return result


def print_eval_report(result, label=""):
    print(f"\n=== EVAL REPORT {label} ===")
    for f, r in result.items():
        c = r["counts"]
        print(f"\n[{f}]  GT present: {r['n_gt_present']}")
        print(
            f"  correct={c.get('correct',0)}  missed={c.get('missed',0)}  "
            f"wrong_value={c.get('wrong_value',0)}  "
            f"wrong_label_token={c.get('wrong_label_token',0)}  "
            f"extra={c.get('extra',0)}  both_null={c.get('both_null',0)}"
        )
        print(f"  P={r['precision']:.3f}  R={r['recall']:.3f}  F1={r['f1']:.3f}")


# Backward-compat: kalau ada file lain yang masih import token_f1
def token_f1(pred_str, gold_str):
    """Deprecated. Gunakan field_score() / evaluate_extraction()."""
    return 1.0 if field_score(pred_str, gold_str, "x") == "correct" else 0.0