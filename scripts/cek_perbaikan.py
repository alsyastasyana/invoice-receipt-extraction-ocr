"""Jalankan dari root proyek setelah menerapkan patch. Hanya memakai standard library."""
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path.cwd()
if not (ROOT / "pipeline/amounts.py").is_file():
    raise SystemExit("Jalankan dari folder berisi app.py setelah menerapkan perbaikan.patch.")

sys.path.insert(0, str(ROOT))
from pipeline.amounts import amount_or_zero
from pipeline import sql_rag as sql
from eval.metrics import evaluate_extraction


class CekNominal(unittest.TestCase):
    def test_format_rupiah(self):
        for raw, target in [("60.000", 60000), ("Rp 60.000", 60000),
                            ("60,000", 60000), ("60.000,00", 60000),
                            ("1.234.567", 1234567), ("12.500,50", 12500.5),
                            ("6O.000", 60000), ("IDR 30.000", 30000),
                            (60000.0, 60000), ("-3.090", -3090)]:
            with self.subTest(raw=raw):
                self.assertEqual(amount_or_zero(raw, strict=True), target)

    def test_label_bukan_nominal(self):
        with self.assertRaises(ValueError):
            amount_or_zero("TOTAL", strict=True)


class CekMetrik(unittest.TestCase):
    def test_exact_match(self):
        rows = lambda values: [{"total_amount": v} for v in values]
        pred = rows([10, 20, 40, "TOTAL", None, None])
        gold = rows([10, 30, None, 50, 60, None])
        result = evaluate_extraction(pred, gold, ["total_amount"])["total_amount"]
        self.assertEqual(result["n_gt_present"], 4)
        self.assertEqual(result["precision"], 0.25)
        self.assertEqual(result["recall"], 0.25)
        self.assertEqual(result["f1"], 0.25)

    def test_jumlah_baris_berbeda(self):
        with self.assertRaises(ValueError):
            evaluate_extraction([{}], [])


class CekRiwayat(unittest.TestCase):
    def setUp(self):
        # database.py memanggil init_db saat diimpor. Muat salinan di folder
        # sementara agar file struk milik pengguna tidak pernah dibuka.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "api/database.py"
        path.parent.mkdir()
        shutil.copyfile(ROOT / "api/database.py", path)
        spec = spec_from_file_location("db_tes", path)
        self.db = module_from_spec(spec)
        spec.loader.exec_module(self.db)
        self.addCleanup(setattr, sql, "_DB_PATH", sql._DB_PATH)
        sql._DB_PATH = self.db.DB_PATH
        self.data = {
            "header": {"store_name": "Contoh", "receipt_date": "03/12/26",
                       "total_price": "Rp 60.000"},
            "line_items": [
                {"name": "Nasi", "category": "Makanan", "item_qty": 2,
                 "item_price": "25.000", "item_discount": "-5.000"},
                {"name": "Teh", "category": "Minuman", "item_price": "15.000"},
            ],
        }
        success, msg, self.rid = self.db.save_receipt(self.data, image_hash="tes")
        self.assertTrue(success, msg)

    def test_sql_dan_json(self):
        with closing(self.db.get_conn()) as conn:
            total, data = conn.execute("SELECT total_price, json_data FROM receipts").fetchone()
            self.assertEqual(total, 60000)
            self.assertEqual(json.loads(data)["header"]["total_price"], total)
            self.assertEqual(conn.execute("SELECT SUM(item_qty*item_price-item_discount) FROM line_items").fetchone()[0], total)

    def test_kategori_tanpa_bulan(self):
        for q in ["Berapa total pengeluaran makanan?",
                  "Berapa total pengeluaran saya untuk kategori Makanan?"]:
            intent = sql._detect_intent(q)
            self.assertEqual(intent, "total_category")
            self.assertEqual(sql.execute_sql_intent(intent, q)[0]["total_price"], 45000)

    def test_kategori_dengan_bulan(self):
        q = "Berapa total pengeluaran makanan Desember 2026?"
        intent = sql._detect_intent(q)
        self.assertEqual(intent, "total_category_month")
        self.assertEqual(sql.execute_sql_intent(intent, q)[0]["total_price"], 45000)
        self.assertEqual(sql._detect_intent("Total pengeluaran per kategori?"), "total_per_category")

    def test_duplikat_dan_hapus(self):
        success, _, _ = self.db.save_receipt(self.data, image_hash="tes")
        self.assertFalse(success)
        self.db.delete_receipt(self.rid)
        self.assertEqual(self.db.get_all_receipts(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
