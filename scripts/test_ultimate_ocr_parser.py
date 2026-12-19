"""Tes parser teks Ultimate OCR tanpa menjalankan model.

Jalankan dari root proyek: python scripts/test_ultimate_ocr_parser.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.ultimate_ocr import (
    _reinsert_linebreaks,
    parse_receipt,
    parsed_items_to_line_items,
)


def parse_items(text):
    parsed = parse_receipt(
        _reinsert_linebreaks(text),
        reconstructed_lines="\n" not in text.strip(),
    )
    items = parsed_items_to_line_items(parsed["items"])
    return [(i["name"], i["item_qty"], i["item_price"], i["item_discount"]) for i in items]


class TestUltimateOCRParser(unittest.TestCase):
    def test_wrapped_restaurant_names_and_quantity(self):
        text = """KUPI RICER X MAKAN SEAFOOD
Date: 01/11/2020 23:49
x2 ESPRESSO 40.000
ICE SHAKEN ESPRESSO
x1 KENTANG 22.000
KENTANG GORENG
x1 PAKET SEAFOOD 900.000
MUKBANG A
Total 962.000
"""
        items = parse_items(text)
        self.assertEqual(items, [
            ("ICE SHAKEN ESPRESSO", 2, 20000, 0),
            ("KENTANG GORENG", 1, 22000, 0),
            ("PAKET SEAFOOD MUKBANG A", 1, 900000, 0),
        ])
        self.assertEqual(sum(qty * price - discount for _, qty, price, discount in items), 962000)

    def test_quantity_formats_and_names_with_numbers(self):
        for item in ("x2 Kopi 40000", "2x Kopi 40000", "2× Kopi 40000",
                     "x 2 Kopi 40000", "Kopi x2 40000", "Kopi 2 x 40000",
                     "2 Kopi 40000", "Kopi 2 40000"):
            with self.subTest(item=item):
                self.assertEqual(parse_items(f"TOKO\n{item}\nTOTAL 40000"), [("Kopi", 2, 20000, 0)])
        self.assertEqual(parse_items("TOKO\nx2 SUSU 600 ML 6000\nTOTAL 6000"),
                         [("SUSU 600 ML", 2, 3000, 0)])
        self.assertEqual(parse_items("TOKO\nx2 CARTRIDGE X100 40000\nMODEL X200\nTOTAL 40000"),
                         [("CARTRIDGE X100 MODEL X200", 2, 20000, 0)])
        self.assertEqual(parse_items("TOKO\n7 UP 2 20000\nTOTAL 20000"), [("7 UP", 2, 10000, 0)])

    def test_name_before_price(self):
        text = """Qty Item Price
KOPI
SUSU 2 40.000
x3 SATE
AYAM
30.000
ROTI 4
40.000
Total 110.000
"""
        self.assertEqual(parse_items(text), [
            ("KOPI SUSU", 2, 20000, 0),
            ("SATE AYAM", 3, 10000, 0),
            ("ROTI", 4, 10000, 0),
        ])

    def test_distinct_item_and_overlapping_name(self):
        text = """Nasi Goreng 25.000
Goreng Spesial
Rice Bowl 30.000
Thank you
Total 55.000
"""
        self.assertEqual(parse_items(text), [
            ("Nasi Goreng Spesial", 1, 25000, 0),
            ("Rice Bowl", 1, 30000, 0),
        ])

    def test_unit_price_columns_and_discount(self):
        text = """SUKADANAU RAYA
KEC. CIKARANG BARAT, KAB. BEKASI, 17
IDM KTG PLSTK 1W BSR 1 500 500
KAHF F.W E&B 100 ML 1 44800 44,800
VOUCHER : (6,300)
K.NAT BW J.LM 400 ML 1 21600 21,600
VOUCHER : (4,700)
IDM MINERAL 600 ML 2 3000 6,000
VOUCHER : (1,000)
TOTAL BELANJA : 60,900
"""
        items = parse_items(text)
        self.assertEqual(items, [
            ("IDM KTG PLSTK 1W BSR", 1, 500, 0),
            ("KAHF F.W E&B 100 ML", 1, 44800, 6300),
            ("K.NAT BW J.LM 400 ML", 1, 21600, 4700),
            ("IDM MINERAL 600 ML", 2, 3000, 1000),
        ])
        self.assertEqual(sum(qty * price - discount for _, qty, price, discount in items), 60900)

    def test_flattened_restaurant_receipt(self):
        text = ("SOLARIA DINE IN Smoked Chicken Fried 1 43,637 Rice Nasi Goreng Bebek 1 45,455 "
                "Cabe Ijo Nasi + Udang Goreng 1 49,091 Tepung I Fu Mie Seafood 1 44,546 "
                "ITEMS: 4 182,729 Total 182,729")
        self.assertEqual(parse_items(text), [
            ("Smoked Chicken Fried Rice", 1, 43637, 0),
            ("Nasi Goreng Bebek Cabe Ijo", 1, 45455, 0),
            ("Nasi + Udang Goreng Tepung", 1, 49091, 0),
            ("I Fu Mie Seafood", 1, 44546, 0),
        ])

    def test_flattened_explicit_quantity(self):
        text = ("KUPI RICER x2 ESPRESSO 40.000 ICE SHAKEN ESPRESSO "
                "x1 KENTANG 22.000 KENTANG GORENG Total 62.000")
        self.assertEqual(parse_items(text), [
            ("ICE SHAKEN ESPRESSO", 2, 20000, 0),
            ("KENTANG GORENG", 1, 22000, 0),
        ])

    def test_previous_parsed_items_default_to_one(self):
        items = parsed_items_to_line_items([{"name": "Teh", "price": "5000"}])
        self.assertEqual(items[0]["item_qty"], 1)
        self.assertEqual(items[0]["item_price"], 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
