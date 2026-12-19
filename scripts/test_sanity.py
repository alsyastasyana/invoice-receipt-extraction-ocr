"""Sanity test untuk metrik & clean_numeric_text. Jalankan: python tests/test_sanity.py"""
import sys, os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from PIL import Image
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from eval.metrics import normalize_amount, field_score
from pipeline.extraction import clean_numeric_text, extract_entities_from_ocr


def test_normalize_amount():
    cases = [
        ("60.000",       60000.0),
        ("1,234.56",     1234.56),
        ("1.234.567",    1234567.0),
        ("Rp 1.234.567", 1234567.0),
        ("6O.000",       60000.0),     # OCR: O → 0
        ("I2.500",       12500.0),     # OCR: I → 1
        ("60 000",       60000.0),     # spasi sebagai separator
        ("TOTAL",        None),
        ("",             None),
        (None,           None),
    ]
    for inp, expected in cases:
        got = normalize_amount(inp)
        assert got == expected, f"normalize_amount({inp!r}) = {got!r}, expected {expected!r}"
    print(f"✅ normalize_amount: {len(cases)} kasus OK")


def test_clean_numeric_text():
    cases = [
        ("TOTAL",          None),
        ("GRAND TOTAL",    None),
        ("60.000",        "60.000"),
        ("60 000",        "60000"),
        ("Rp 1.234.567",  "1.234.567"),
        ("6O.000",        "60.000"),
        ("TOTAL 91000",   "91000"),
        ("Subtotal 60.000", "60.000"),
        ("Tax 10% Rp9.100", "9.100"),
        ("Tax 10 %",      None),
        ("PB1",           None),
        ("DISCOUNT -3.090", "-3.090"),
        ("Diskon (5.000)", "(5.000)"),
        ("TOTAL 0",       "0"),
        ("TOTAL IDR 1 234,56", "1234,56"),
        ("TOTAL I2.5OO",  "12.500"),
        ("TOTAL 01/12/2026", None),
        ("",               None),
        (None,             None),
    ]
    for inp, expected in cases:
        got = clean_numeric_text(inp)
        assert got == expected, f"clean_numeric_text({inp!r}) = {got!r}, expected {expected!r}"
    print(f"✅ clean_numeric_text: {len(cases)} kasus OK")


def test_layoutlm_amount_postprocessing():
    entities = [
        {"label": "TOTAL_PRICE", "text": "TOTAL 91000"},
        {"label": "TOTAL_PRICE", "text": "TOTAL"},
        {"label": "SUBTOTAL", "text": "Subtotal 81.900"},
        {"label": "TAX_PRICE", "text": "Tax 10% 9.100"},
        {"label": "TAX_PRICE", "text": "Tax 10%"},
        {"label": "DISCOUNT", "text": "DISCOUNT 0"},
        {"label": "ITEM_NAME", "text": "Kopi"},
        {"label": "ITEM_PRICE", "text": "Harga Rp 45.500"},
        {"label": "ITEM_DISCOUNT", "text": "Diskon (5.000)"},
    ]
    model, processor = MagicMock(), MagicMock()
    model.parameters.return_value = iter([torch.zeros(1)])
    model.return_value = SimpleNamespace(logits=torch.zeros(1, 1, 31))
    processor.return_value.word_ids.return_value = [None]
    processor.return_value.items.return_value = []
    with patch("pipeline.extraction._load_ml_model", return_value=(model, processor)), \
         patch("pipeline.extraction.extract_entities", return_value=entities):
        result = extract_entities_from_ocr(
            SimpleNamespace(words=[]), Image.new("RGB", (10, 10)), ml_repo="test",
            use_regex=False, use_llm_gate=False,
        )
    assert result["header"] == {"total_price": 91000.0, "subtotal": 81900.0,
                                "tax_price": 9100.0, "discount": 0.0}
    assert result["line_items"] == [{"name": "Kopi", "item_price": 45500.0,
                                     "item_discount": -5000.0}]
    print("✅ LayoutLMv3 amount postprocessing: OK")


def test_field_score():
    cases = [
        ("TOTAL",  "60.000", "total_amount", "wrong_label_token"),
        (None,     "60.000", "total_amount", "missed"),
        ("60.000", None,     "total_amount", "extra"),
        (None,     None,     "total_amount", "both_null"),
        ("60.000", "60.000", "total_amount", "correct"),
        ("50.000", "60.000", "total_amount", "wrong_value"),
        ("60.000", "60000",  "total_amount", "correct"),
        ("INDOMARET", "Indomaret", "store_name", "correct"),
        ("Alfamart",  "Indomaret", "store_name", "wrong_value"),
    ]
    for p, g, f, expected in cases:
        got = field_score(p, g, f)
        assert got == expected, f"field_score({p!r}, {g!r}, {f!r}) = {got!r}, expected {expected!r}"
    print(f"✅ field_score: {len(cases)} kasus OK")


if __name__ == "__main__":
    test_normalize_amount()
    test_clean_numeric_text()
    test_layoutlm_amount_postprocessing()
    test_field_score()
    print("\n🎉 Semua sanity test lolos.")
