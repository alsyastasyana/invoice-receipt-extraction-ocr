"""Normalisasi nominal bersama untuk OCR dan penyimpanan, tanpa memuat model."""
import math
import re
import unicodedata
from decimal import Decimal


def normalize_amount(value):
    if value is None:
        return None
    value = unicodedata.normalize("NFKC", str(value)).strip()
    negative = value.startswith("(") and value.endswith(")")
    value = re.sub(r"(?i)\b(?:rp\.?|idr)\s*", "", value.strip("()")).strip()
    if value.startswith(("-", "+")):
        negative = negative or value.startswith("-")
        value = value[1:].strip()
    value = re.sub(r"(?<=\d)\s+(?=\d)", "", value)
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", value):
        return None

    parts = re.split(r"[.,]", value)
    fractional = len(parts) > 1 and len(parts[-1]) <= 2
    integer_parts = parts[:-1] if fractional else parts
    if len(integer_parts) > 1 and any(len(part) != 3 for part in integer_parts[1:]):
        return None
    amount = "".join(integer_parts)
    if fractional:
        amount += "." + parts[-1]
    decimal = Decimal(amount)
    if negative:
        decimal = -decimal
    return "0" if decimal == 0 else format(decimal.normalize(), "f")


def amount_or_zero(value, *, strict=False):
    """Konversi teks nominal. Tolak input yang tak terbaca saat konfirmasi."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if re.search(r"\d", text):
            text = re.sub(r"\bIDR\s*", "", text, flags=re.I)
            text = text.translate(str.maketrans({"O": "0", "I": "1", "l": "1"}))
        amount = normalize_amount(text)
        number = float(amount) if amount is not None else None
    if number is not None and math.isfinite(number):
        return number
    if strict:
        raise ValueError("Nominal tidak terbaca. Periksa total, pajak, harga dan diskon.")
    return 0.0
