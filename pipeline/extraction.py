import torch
import re
import unicodedata
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from pipeline.decoder import extract_entities
from pipeline.train_utils import id2label
from pipeline.llm_extraction import extract_with_llm

from pipeline.ultimate_ocr import parse_receipt, parsed_items_to_line_items as _parsed_items_to_line_items
from pipeline.amounts import amount_or_zero as _safe_float, normalize_amount

_model = None
_processor = None


def _load_ml_model(model_repo):
    global _model, _processor
    if _model is None:
        print(f"Memuat model dari {model_repo}...")
        _processor = LayoutLMv3Processor.from_pretrained(model_repo, apply_ocr=False)
        _model = LayoutLMv3ForTokenClassification.from_pretrained(model_repo)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(device)
        _model.eval()
        print(f"✅ Model siap di {device}")
    return _model, _processor


# ==========================================
# HELPERS: konversi nilai
# ==========================================
def _is_empty_val(v) -> bool:
    """True jika v None/kosong atau bernilai 0 (numerik atau string)."""
    if v is None:
        return True
    s = str(v).strip().replace(",", "").replace(".", "")
    if s in ("", "0"):
        return True
    try:
        return float(str(v).replace(",", "")) == 0.0
    except ValueError:
        return False


def clean_numeric_text(text):
    """Ambil nominal terakhir yang valid dari entitas OCR bertanda label."""
    if text is None:
        return None
    raw = unicodedata.normalize("NFKC", str(text)).strip()
    raw = re.sub(r"\b(?:Rp\.?|IDR)\s*", "", raw, flags=re.IGNORECASE)
    # Batasi koreksi O/I/l pada kandidat angka agar huruf pada label tidak ikut terbaca.
    digits = r"[0-9OIl]"
    amount = rf"{digits}+(?:[ \t]+{digits}{{3}})*(?:[.,]{digits}+)*"
    pattern = rf"(?<![\w.,/])(?:\(\s*)?[+-]?\s*{amount}(?:\s*\))?(?![\w.,/]|\s*%)"
    for match in reversed(list(re.finditer(pattern, raw))):
        candidate = match.group().strip()
        if not any(char.isdigit() for char in candidate):
            continue
        candidate = candidate.translate(str.maketrans({"O": "0", "I": "1", "l": "1"}))
        candidate = re.sub(r"(?<=\d)[ \t]+(?=\d)", "", candidate)
        if normalize_amount(candidate) is not None:
            return candidate
    return None


# ==========================================
# HEADER REGEX FALLBACK — typo-tolerant + lengkap
# ==========================================
def apply_regex_fallback(ocr_text: str, formatted_header: dict) -> dict:
    text_upper = ocr_text.upper()

    _as_num = _safe_float

    # ── 1. TOTAL (typo-tolerant) ──
    match_total = re.search(
        r"(?:GRAND\s*TOTAL|GRANDTOTAL|"
        r"TOTAL\s*BELAN[IJ]A+|"
        r"TOTAL\s*BAYAR|"
        r"TOTAL\s*TAGIHAN|"
        r"TOTAL\s*AKHIR|"
        r"TOTAL\s*PEMBAYARAN|"
        r"TOTAL\s*HARGA|"
        r"JUMLAH(?!\s*(?:ITEM|QTY|BARANG|SEBELUM)))[^\d\n]*([\d.,]+)",
        text_upper,
    )
    if not match_total:
        match_total = re.search(r"(?:^|\n)\s*TOTAL\s*[:.]?\s*([\d.,]+)", text_upper)
    if match_total:
        formatted_header["total_price"] = match_total.group(1)

    # ── 2. TAX ──
    tax_value = None

    # 2a. PB1 / PBI (pajak restoran)
    m = re.search(
        r"(?:PB[-\s]?1|PBI)\s*(?:\([^)]*\))?\s*(?:\d+[.,]?\d*%\s*)?[:=]?\s*([\d.,]+)",
        text_upper,
    )
    if m:
        tax_value = m.group(1)

    # 2b. PPN / PAJAK / TAX dengan nominal eksplisit (": 7.224" atau "= 6.144")
    if not tax_value:
        explicit = re.findall(
            r"(?:PPN|PAJAK|TAX)[ \t]*(?:\([^)\n]*\))?[ \t]*[:=][ \t]*"
            r"(?:\d+(?:[.,]\d+)?[ \t]*%[ \t]*)?(?:RP\.?[ \t]*)?"
            r"(\d[\d.,]*)(?![\d.,]|[ \t]*%)",
            text_upper,
        )
        if explicit:
            tax_value = explicit[-1]

    # 2c. "Termasuk PPN" tanpa nominal terpisah → 0
    if not tax_value and ("TERMASUK PPN" in text_upper or "INCLUDED" in text_upper):
        tax_value = "0"

    if tax_value:
        formatted_header["tax_price"] = tax_value

    # ── 3. SUBTOTAL ──
    match_sub = re.search(
        r"(?:SUB\s*[-\s]?TOTAL|SUBTTL)\s*(?:\([^)]*\))?\s*[:=]?\s*([\d.,]+)",
        text_upper,
    )
    if match_sub:
        formatted_header["subtotal"] = match_sub.group(1)
    elif _is_empty_val(formatted_header.get("subtotal")):
        # "Total Item 3  62.000"
        match_ti = re.search(r"TOTAL\s*ITEM\s+\d+\s+([\d.,]+)", text_upper)
        if match_ti:
            formatted_header["subtotal"] = match_ti.group(1)
        else:
            # "ITEMS: 15  439,100"
            match_it = re.search(r"ITEMS?\s*:\s*\d+\s+([\d.,]+)", text_upper)
            if match_it:
                formatted_header["subtotal"] = match_it.group(1)

    # ── 4. DISCOUNT ── (prioritas "Hemat Produk" untuk struk retail)
    match_disc = re.search(r"HEMAT\s*PRODUK[^\d\n]*([\d.,]+)", text_upper)
    if not match_disc:
        match_disc = re.search(
            r"(?:TOTAL\s*)?(?:DISC(?:OUNT)?\.?|DISKON|POTONGAN)[^\d\n]*([\d.,]+)",
            text_upper,
        )
    if not match_disc:
        match_disc = re.search(r"HEMAT[^\d\n]*([\d.,]+)", text_upper)
    if match_disc:
        formatted_header["discount"] = match_disc.group(1)

    # ── 5. TANGGAL ──
    current_date = formatted_header.get("receipt_date")
    if not current_date or str(current_date).lower() == "unknown":
        match_date1 = re.search(
            r"\b(\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+\'?\d{2,4})\b",
            text_upper,
        )
        match_date2 = re.search(r"\b(\d{2}[-/]\d{2}[-/]\d{2,4})\b", text_upper)
        if match_date1:
            formatted_header["receipt_date"] = match_date1.group(1)
        elif match_date2:
            formatted_header["receipt_date"] = match_date2.group(1)

    # ── 6. Bidirectional fill total ↔ subtotal ──
    total_val = _as_num(formatted_header.get("total_price"))
    sub_val = _as_num(formatted_header.get("subtotal"))

    if total_val <= 0 and sub_val > 0:
        formatted_header["total_price"] = formatted_header["subtotal"]
        total_val = sub_val
    if sub_val <= 0 and total_val > 0:
        formatted_header["subtotal"] = formatted_header["total_price"]
        sub_val = total_val

    # ── 7. Derive subtotal = total + discount (hanya jika ada baris "Total Item N") ──
    if sub_val <= 0:
        t = _as_num(formatted_header.get("total_price"))
        d = _as_num(formatted_header.get("discount"))
        has_ti = bool(re.search(r"TOTAL\s*ITEM\s+\d+", text_upper))
        if t > 0 and d > 0 and has_ti:
            s = t + abs(d)
            formatted_header["subtotal"] = f"{s:.0f}" if s == int(s) else f"{s:.2f}"
        elif t > 0:
            formatted_header["subtotal"] = formatted_header["total_price"]

    return formatted_header


# ==========================================
# HELPER: rekonstruksi baris dari bounding box OCRWord
# ==========================================
def _lines_from_ocr_words(ocr_result) -> str:
    """
    Rekonstruksi baris dari OCRWord (doctr) memakai bounding box.
    Kelompokkan kata berdasarkan y-center, lalu urutkan x di tiap baris.
    """
    words = ocr_result.words
    if not words:
        return ""

    heights = []
    for w in words:
        ys = [p[1] for p in w.bbox]
        h = max(ys) - min(ys)
        if h > 0:
            heights.append(h)
    median_h = sorted(heights)[len(heights) // 2] if heights else 20
    tol = max(6, median_h * 0.6)

    items = []
    for w in words:
        xs = [p[0] for p in w.bbox]
        ys = [p[1] for p in w.bbox]
        cy = (min(ys) + max(ys)) / 2
        cx = min(xs)
        items.append((cy, cx, w.text))

    items.sort(key=lambda t: (t[0], t[1]))

    lines = []
    current = [items[0]]
    current_y = items[0][0]

    for item in items[1:]:
        cy, cx, text = item
        if abs(cy - current_y) <= tol:
            current.append(item)
        else:
            current.sort(key=lambda t: t[1])
            lines.append(" ".join(t[2] for t in current))
            current = [item]
            current_y = cy

    if current:
        current.sort(key=lambda t: t[1])
        lines.append(" ".join(t[2] for t in current))

    return "\n".join(lines)


# ==========================================
# HELPER: deteksi line_items ML buruk
# ==========================================
def _is_ml_items_poor(ml_items, total_hint=None) -> bool:
    if not ml_items:
        return True

    garbage_kw = [
        "JL.", "PT", "NPWP", "KEC.", "KAB.", "BOULEVARD",
        "RECEIPT", "DATE", "CASHIER", "CHK", "DINE IN",
        "TOTAL DISCOUNT", "NO CUSTOMER",
        "POIN", "STRUK", "ALFAGIFT", "MEMBER", "EXPIRED",
        "KRITIK", "SARAN", "POTENSI", "APLIKASI", "PROMO",
        "DESKRIPSI", "METODE", "PEMBAYARAN", "TERIMA KASIH", "TELP",
    ]
    garbage_hits = sum(
        1 for it in ml_items
        if any(k in str(it.get("name", "")).upper() for k in garbage_kw)
    )
    if garbage_hits >= 1:
        return True

    prices = [
        _safe_float(it.get("item_price"))
        for it in ml_items
        if _safe_float(it.get("item_price")) > 0
    ]
    if not prices:
        return True

    # Heuristik: harga terlalu kecil → kemungkinan ML salah parse (mis. "3.09" = 3.090)
    if max(prices) < 100:
        return True

    return False


# ==========================================
# ENTRY POINT
# ==========================================
def extract_entities_from_ocr(
    ocr_result, image, ml_repo=None,
    use_regex=True,
    use_llm_gate=True,
    use_item_regex_fallback=True,
):
    if ml_repo is None:
        return {"error": "Baseline belum diimplementasikan di fungsi ini"}

    words = [w.text for w in ocr_result.words]
    boxes = []
    width, height = image.size

    for w in ocr_result.words:
        xs = [p[0] for p in w.bbox]
        ys = [p[1] for p in w.bbox]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        box = [
            int(1000 * x_min / width), int(1000 * y_min / height),
            int(1000 * x_max / width), int(1000 * y_max / height),
        ]
        boxes.append(box)

    model, processor = _load_ml_model(ml_repo)
    device = next(model.parameters()).device

    encoding = processor(
        image, words, boxes=boxes, return_tensors="pt",
        truncation=True, padding="max_length", max_length=512,
    )

    word_ids = encoding.word_ids()
    encoding.pop("word_ids", None)
    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)

    predictions = outputs.logits.argmax(-1).squeeze().tolist()
    if isinstance(predictions, int):
        predictions = [predictions]

    raw_entities = extract_entities(words, predictions, word_ids)

    # ==========================================
    # FORMATTING & POST-PROCESSING (ML)
    # ==========================================
    formatted = {"header": {}, "line_items": []}
    current_item = {}

    for ent in raw_entities:
        label = ent["label"].lower()
        text = ent["text"]

        if label.startswith("item_") or label == "unit_price":
            if label == "item_name":
                if current_item:
                    formatted["line_items"].append(current_item)
                current_item = {"name": text}
            else:
                if label in ["item_price", "unit_price", "item_subtotal", "item_discount"]:
                    amount = clean_numeric_text(text)
                    if amount is None:
                        continue
                    text = _safe_float(amount)
                current_item[label] = text
        else:
            if label in ["total_price", "tax_price", "subtotal", "discount"]:
                amount = clean_numeric_text(text)
                if amount is None:
                    continue
                text = _safe_float(amount)
            formatted["header"][label] = text

    if current_item:
        formatted["line_items"].append(current_item)

    # 1. GABUNGKAN ITEM YANG TERPOTONG (ML)
    cleaned_items = []
    temp_item = None

    for item in formatted["line_items"]:
        if "name" in item and "item_price" not in item:
            noise_keywords = ["BUKTI", "PEMBAYARAN", "MUTIARA", "SOMOPURO", "JOGJA", "NPWP"]
            if any(k in item["name"].upper() for k in noise_keywords) or len(item["name"]) <= 1:
                continue

        if temp_item is None:
            temp_item = item.copy()
        else:
            if "item_price" not in temp_item and "item_price" in item:
                if "name" in temp_item and "name" in item:
                    temp_item["name"] = temp_item["name"] + " " + item["name"]
                    for k, v in item.items():
                        if k != "name":
                            temp_item[k] = v
                else:
                    temp_item.update(item)
            else:
                cleaned_items.append(temp_item)
                temp_item = item.copy()

    if temp_item:
        cleaned_items.append(temp_item)

    formatted["line_items"] = cleaned_items

    # ==========================================
    # 2. REKONSTRUKSI BARIS (untuk regex & LLM)
    # ==========================================
    line_text = _lines_from_ocr_words(ocr_result)

    # ==========================================
    # 3. REGEX HEADER + PARSE_RECEIPT (pre-komputasi)
    # ==========================================
    regex_parsed = None
    if use_regex:
        formatted["header"] = apply_regex_fallback(line_text, formatted["header"])
        try:
            regex_parsed = parse_receipt(line_text)
        except Exception as e:
            regex_parsed = None
            print(f"⚠️ parse_receipt error: {e}")

        # Top-up header kosong dari parse_receipt (hanya field yang masih kosong/0)
        if regex_parsed:
            for hkey, pkey in [
                ("total_price", "total"),
                ("tax_price", "tax"),
                ("subtotal", "subtotal"),
                ("discount", "discount"),
            ]:
                if _is_empty_val(formatted["header"].get(hkey)) and regex_parsed.get(pkey):
                    formatted["header"][hkey] = regex_parsed[pkey]

            # Sinkronisasi total ↔ subtotal
            if _is_empty_val(formatted["header"].get("subtotal")) and not _is_empty_val(formatted["header"].get("total_price")):
                formatted["header"]["subtotal"] = formatted["header"]["total_price"]
            if _is_empty_val(formatted["header"].get("total_price")) and not _is_empty_val(formatted["header"].get("subtotal")):
                formatted["header"]["total_price"] = formatted["header"]["subtotal"]

    # ==========================================
    # 4. LLM GATE — dijalankan SEBELUM item regex fallback
    # ==========================================
    llm_succeeded = False
    if use_llm_gate:
        total_val = formatted["header"].get("total_price")
        is_bad_total = (
            total_val is None
            or len(str(total_val).replace(".", "").replace(",", "")) < 3
        )

        text_upper = line_text.upper()

        garbage_keywords = [
            "JL.", "PT", "NPWP", "BOULEVARD", "KEC.", "KAB.",
            "RECEIPT", "DATE", "DINE IN", "CASHIER", "NO CUSTOMER", "ROUNDING",
            "POIN", "STRUK", "ALFAGIFT", "KRITIK", "SARAN", "POTENSI",
            "DESKRIPSI", "METODE", "PEMBAYARAN", "MEMBER",
        ]
        has_garbage_items = any(
            any(k in str(item.get("name", "")).upper() for k in garbage_keywords)
            for item in formatted["line_items"]
        )
        has_pb1 = any(k in text_upper for k in ["PB1", "PBI", "ROUNDING"])

        # Trigger LLM jika header buruk / item sampah / PB1
        # atau semua harga item terlalu kecil (heuristik ML salah parse)
        small_prices = False
        if formatted["line_items"]:
            _prices = [
                _safe_float(it.get("item_price"))
                for it in formatted["line_items"]
                if _safe_float(it.get("item_price")) > 0
            ]
            if _prices and max(_prices) < 100:
                small_prices = True

        if is_bad_total or not formatted["line_items"] or has_garbage_items or has_pb1 or small_prices:
            print("\n" + "!" * 60)
            print("🚨 [LLM GATE] Terdeteksi struk kompleks. Beralih ke LLM...")
            print("!" * 60)
            llm_result = extract_with_llm(line_text)

            if "error" not in llm_result:
                print("✅ LLM Extraction Berhasil! Menimpa hasil ML.")
                if llm_result.get("store_name"):
                    formatted["header"]["store_name"] = llm_result.get("store_name")
                if llm_result.get("receipt_date"):
                    formatted["header"]["receipt_date"] = str(llm_result.get("receipt_date"))
                if llm_result.get("total_price"):
                    formatted["header"]["total_price"] = str(llm_result.get("total_price"))
                if llm_result.get("tax_price"):
                    formatted["header"]["tax_price"] = str(llm_result.get("tax_price"))
                if llm_result.get("subtotal"):
                    formatted["header"]["subtotal"] = str(llm_result.get("subtotal"))
                if llm_result.get("line_items"):
                    formatted["line_items"] = llm_result.get("line_items")
                    llm_succeeded = True

    # ==========================================
    # 5. ITEM REGEX FALLBACK — hanya jika LLM gagal
    # ==========================================
    if use_regex and use_item_regex_fallback and not llm_succeeded and regex_parsed:
        if _is_ml_items_poor(formatted["line_items"], formatted["header"].get("total_price")):
            regex_items = regex_parsed.get("items", [])
            if regex_items:
                formatted["line_items"] = _parsed_items_to_line_items(regex_items)
                print("🧩 [ITEM REGEX FALLBACK] Line items ML buruk → diganti hasil regex")

    return formatted
