"""Uji alur UI tanpa mengubah database atau memanggil layanan AI.

Jalankan dari root proyek: python -m unittest discover -s scripts -p test_ui.py
"""

from io import BytesIO
from datetime import date
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

from PIL import Image
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ui.api import ApiError, ReceiptAPI
from ui.common import rupiah
from ui.scan import make_preview, validate_draft


def sample_data():
    return {"engine": "ultimate_ocr_v2", "header": {"store_name": "Kedai Contoh", "receipt_date": "2026-12-18",
            "total_price": "40.000", "subtotal": "40.000", "tax_price": "0"},
            "line_items": [{"name": "Kopi", "category": "Minuman", "item_qty": 2, "item_price": "20.000", "item_discount": 0}]}


class FakeAPI:
    def __init__(self):
        self.extractions = []
        self.saves = []
        self.list_calls = 0
        self.deletes = []
        self.questions = []
        self.records = [{"id": n, "receipt_date": "2026-12-18", "upload_date": "2026-12-18T11:00:00",
                         "data": sample_data()} for n in range(1, 11)]

    def extract(self, upload, options):
        self.extractions.append((upload, options))
        return sample_data()

    def save(self, data, image_hash, force_save=False):
        self.saves.append((data, image_hash, force_save))
        if not force_save:
            raise ApiError("Struk mungkin sudah tersimpan.", "Struk serupa.", 409)
        return {"status": "success", "receipt_id": 11}

    def receipts(self):
        self.list_calls += 1
        return list(self.records)

    def delete(self, receipt_id):
        self.deletes.append(receipt_id)
        self.records = [record for record in self.records if record["id"] != receipt_id]
        return {"status": "success"}

    def ask(self, question):
        self.questions.append(question)
        if len(self.questions) == 1:
            raise ApiError("Pertanyaan belum berhasil dijawab.")
        return {"answer": "Total pengeluaran Rp40.000.", "route": "sql", "sql_used": "SELECT 1"}


def image_bytes(size=(200, 400)):
    with BytesIO() as buffer:
        Image.new("RGB", size, "white").save(buffer, "PNG")
        return buffer.getvalue()


class TestUI(unittest.TestCase):
    def run_app(self, app):
        app.run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        return app

    def create_app(self):
        api = FakeAPI()
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        app.session_state["receipt_api"] = api
        self.run_app(app)
        return app, api

    def button(self, app, label):
        return next(button for button in app.button if button.label == label)

    def navigate(self, app, page_index):
        self.assertFalse(any('class="app-brand"' in item.value for item in app.markdown))
        app.button(key="open_navigation").click()
        self.run_app(app)
        self.assertTrue(app.get("dialog"))
        brands = [item.value for item in app.markdown if 'class="app-brand"' in item.value]
        self.assertEqual(len(brands), 1)
        self.assertIn("Invoice &amp; Receipt AI", brands[0])
        self.assertIn("Ekstraksi struk dan invoice", brands[0])
        app.button(key=f"nav_page_{page_index}").click()
        self.run_app(app)
        self.assertFalse(app.get("dialog"))
        self.assertFalse(any('class="app-brand"' in item.value for item in app.markdown))

    def test_scan_and_duplicate_confirmation(self):
        app, api = self.create_app()
        self.assertTrue(self.button(app, "Baca struk").disabled)
        raw = image_bytes()
        app.session_state["receipt_scan"]["upload"] = {"name": "test.png", "mime": "image/png",
            "bytes": raw, "hash": "test-hash", "preview": make_preview(raw)}
        self.run_app(app)
        app.selectbox(key="scan_pref_mode").select("local")
        self.run_app(app)
        self.button(app, "Baca struk").click()
        self.run_app(app)
        self.assertEqual(len(api.extractions), 1)
        self.assertEqual(api.extractions[0][0]["bytes"], raw)
        self.assertEqual(api.extractions[0][1]["engine"], "ultimate_ocr")
        self.assertFalse(app.metric)
        self.assertFalse(any(button.label == "Bandingkan Semua Model" for button in app.button))
        self.assertTrue(any("Engine yang digunakan: Ultimate OCR v2" in caption.value for caption in app.caption))
        self.assertFalse(any("Waktu ekstraksi (detik)" in frame.value.columns for frame in app.dataframe))
        self.button(app, "Simpan struk").click()
        self.run_app(app)
        self.assertEqual(len(api.saves), 1)
        self.assertFalse(api.saves[0][2])
        next(box for box in app.checkbox if "transaksi berbeda" in box.label).check()
        self.button(app, "Simpan struk").click()
        self.run_app(app)
        data, digest, force = api.saves[-1]
        self.assertTrue(force)
        self.assertEqual(digest, "test-hash")
        self.assertEqual(data["header"]["total_price"], 40000)
        self.assertEqual(data["line_items"][0]["item_price"], 20000)
        self.assertTrue(app.session_state["receipt_scan"]["saved"])

    def test_history_cache_and_confirm_delete(self):
        app, api = self.create_app()
        self.navigate(app, 2)
        self.assertEqual(api.list_calls, 1)
        self.button(app, "Berikutnya").click()
        self.run_app(app)
        self.assertEqual(api.list_calls, 1)
        self.button(app, "Hapus struk").click()
        self.run_app(app)
        self.assertEqual(api.deletes, [])
        self.button(app, "Batal").click()
        self.run_app(app)
        self.assertEqual(api.deletes, [])
        self.button(app, "Hapus struk").click()
        self.run_app(app)
        self.button(app, "Ya, hapus struk").click()
        self.run_app(app)
        self.assertEqual(api.deletes, [2])
        self.assertEqual(api.list_calls, 2)

    def test_history_search_filters_sorting_and_product_details(self):
        app, api = self.create_app()
        api.records = []
        entries = [
            (1, "Kedai Kopi", "2026-12-01", "INV-100", 40000, "Kopi susu", 2, 20000, 1000),
            (2, "Warung Pasta", "2026-11-15", "INV-200", 92400, "Spaghetti", 1, 92400, 0),
            (3, "Toko Roti", "Unknown", "", 18000, "Roti", 2, 9000, 0),
            (4, "Warung Pasta", "2026-12-19", "INV-400", 20000, "Lemon tea", 2, 10000, 0),
        ]
        for number, store, day, invoice, total, name, qty, price, discount in entries:
            api.records.append({
                "id": number, "receipt_date": day, "upload_date": "2026-12-19T11:00:00",
                "data": {"header": {"store_name": store, "receipt_date": day, "invoice_number": invoice,
                                    "total_price": total, "subtotal": total, "tax_price": 0},
                         "line_items": [{"name": name, "category": "Makanan", "item_qty": qty,
                                         "item_price": price, "item_discount": discount}]},
            })
        self.navigate(app, 2)
        self.assertEqual(app.session_state["history_selected_receipt"], "id_4")
        self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Struk tersimpan"), "4")
        self.assertEqual(api.list_calls, 1)

        app.button(key="history_select_id_1").click()
        self.run_app(app)
        self.assertEqual(app.session_state["history_selected_receipt"], "id_1")
        self.assertTrue(any("Nomor struk/invoice INV-100" in caption.value for caption in app.caption))
        product_table = app.dataframe[0].value
        self.assertEqual(product_table.iloc[0]["Nama produk"], "Kopi susu")
        self.assertEqual(product_table.iloc[0]["Diskon item"], "Rp1.000")
        self.assertEqual(product_table.iloc[0]["Total item"], "Rp39.000")

        for query, selected in (("warung pasta spaghetti", "id_2"), ("inv-100", "id_1"), ("92400", "id_2"),
                                ("18.000", "id_3"), ("19-12-2026 Lemon", "id_4")):
            app.text_input(key="history_query").set_value(query)
            self.run_app(app)
            self.assertEqual(app.session_state["history_selected_receipt"], selected)
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Struk ditemukan"), "1")

        app.button(key="reset_history_filters").click()
        self.run_app(app)
        self.assertEqual(app.text_input(key="history_query").value, "")
        app.date_input(key="history_dates").set_value((date(2026, 12, 1), date(2026, 12, 31)))
        self.run_app(app)
        self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Struk ditemukan"), "2")
        self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Total sesuai filter"), "Rp60.000")
        app.selectbox(key="history_sort").select("Nominal terbesar")
        self.run_app(app)
        self.assertEqual(app.session_state["history_selected_receipt"], "id_1")
        self.assertEqual(app.dataframe[0].value.iloc[0]["Nama produk"], "Kopi susu")
        self.assertEqual(api.list_calls, 1)

        app.button(key="reset_history_filters").click()
        self.run_app(app)
        self.assertFalse(app.date_input(key="history_dates").value)
        self.assertEqual(app.selectbox(key="history_sort").value, "Terakhir disimpan")
        app.selectbox(key="history_sort").select("Tanggal struk terlama")
        self.run_app(app)
        self.assertEqual(app.session_state["history_selected_receipt"], "id_2")
        keys = [button.key for button in app.button if button.key and button.key.startswith("history_select_")]
        self.assertEqual(keys, ["history_select_id_2", "history_select_id_1", "history_select_id_4", "history_select_id_3"])
        app.text_input(key="history_query").set_value("tidak ada hasil")
        self.run_app(app)
        self.assertTrue(any("Tidak ditemukan struk" in item.value for item in app.info))
        self.assertFalse(app.dataframe)
        app.button(key="refresh_receipt_history").click()
        self.run_app(app)
        self.assertEqual(api.list_calls, 2)

    def test_chat_retry_preserves_question_and_answer(self):
        app, api = self.create_app()
        self.navigate(app, 1)
        self.assertEqual(app.session_state["selected_page"], "Tanya pengeluaran")
        self.button(app, "Berapa total pengeluaran saya bulan ini?").click()
        self.run_app(app)
        self.assertEqual(len(api.questions), 1)
        self.button(app, "Coba pertanyaan lagi").click()
        self.run_app(app)
        self.assertEqual(len(api.questions), 2)
        messages = app.session_state["receipt_chat"]["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["details"]["route"], "sql")
        self.assertFalse(app.expander)
        self.assertTrue(any(item.value == "Total pengeluaran Rp40.000." for item in app.markdown))

    def test_chat_displays_answer_without_source_or_technical_panels(self):
        app, api = self.create_app()
        answer = "Produk termahal adalah Kopi seharga **Rp20.000**."
        api.ask = Mock(return_value={"answer": answer, "route": "vector",
                                    "sources": [{"receipt_id": 1, "store": "Kedai Contoh", "score": 0.95}]})
        self.navigate(app, 1)
        self.button(app, "Apa produk termahal yang pernah saya beli?").click()
        self.run_app(app)
        self.assertTrue(any(item.value == answer for item in app.markdown))
        self.assertFalse(app.expander)
        self.assertFalse(any("Jawaban menggunakan struk" in item.value for item in app.caption))

    def test_upload_and_preferences_survive_navigation(self):
        app, api = self.create_app()
        raw = image_bytes()
        app.session_state["receipt_scan"]["upload"] = {"name": "test.png", "mime": "image/png",
            "bytes": raw, "hash": "test-hash", "preview": make_preview(raw)}
        self.run_app(app)
        app.selectbox(key="scan_pref_mode").select("local")
        self.run_app(app)
        self.navigate(app, 1)
        self.navigate(app, 0)
        self.assertEqual(app.selectbox(key="scan_pref_mode").value, "local")
        self.assertEqual(app.session_state["receipt_scan"]["upload"]["hash"], "test-hash")
        self.assertFalse(self.button(app, "Baca struk").disabled)
        self.assertEqual(api.extractions, [])

    def test_review_warning_and_failed_read_keeps_result(self):
        app, api = self.create_app()
        raw = image_bytes()
        result = sample_data()
        result["header"]["tax_price"] = "4.000"
        result["extraction_time_seconds"] = 12.5
        state = app.session_state["receipt_scan"]
        state.update(upload={"name": "test.png", "mime": "image/png", "bytes": raw,
            "hash": "test-hash", "preview": make_preview(raw)}, result=result, result_mode="local",
            comparison={"local": {"extraction_seconds": 12.5}}, batch={"next_index": 0}, result_api_seconds=12.5)
        self.run_app(app)
        self.assertFalse(any(key in app.session_state["receipt_scan"] for key in ("comparison", "batch", "result_api_seconds")))
        self.assertEqual(api.extractions, [])
        self.assertTrue(any("Total bayar sama dengan subtotal" in warning.value for warning in app.warning))
        api.extract = Mock(side_effect=ApiError("Pembacaan gagal."))
        self.button(app, "Baca ulang struk").click()
        self.run_app(app)
        self.assertTrue(any("Pembacaan gagal" in message.value for message in app.error))
        self.assertEqual(app.session_state["receipt_scan"]["result"]["header"], result["header"])
        self.assertFalse(app.metric)

    def test_review_corrections_refresh_summary_and_preserve_draft_until_saved(self):
        app, api = self.create_app()
        raw = image_bytes()
        app.session_state["receipt_scan"]["upload"] = {"name": "test.png", "mime": "image/png",
            "bytes": raw, "hash": "test-hash", "preview": make_preview(raw)}
        api.save = Mock(return_value={"status": "success", "receipt_id": 11})
        self.run_app(app)
        self.button(app, "Baca struk").click()
        self.run_app(app)
        self.assertTrue(any(item.label == "Foto referensi" for item in app.expander))
        self.assertTrue(any("Total produk setelah diskon item Rp40.000" in caption.value for caption in app.caption))

        revision = app.session_state["receipt_scan"]["revision"]
        app.text_input(key=f"receipt_store_{revision}").set_value("Kedai Baru")
        app.text_input(key=f"receipt_invoice_{revision}").set_value("INV-123")
        app.text_input(key=f"receipt_total_{revision}").set_value("")
        self.button(app, "Terapkan koreksi").click()
        self.run_app(app)
        api.save.assert_not_called()
        self.assertTrue(any("Isi total bayar" in error.value for error in app.error))

        revision = app.session_state["receipt_scan"]["revision"]
        self.assertEqual(app.text_input(key=f"receipt_store_{revision}").value, "Kedai Baru")
        self.assertEqual(app.text_input(key=f"receipt_invoice_{revision}").value, "INV-123")
        app.text_input(key=f"receipt_date_{revision}").set_value("19/12/2026")
        app.text_input(key=f"receipt_subtotal_{revision}").set_value("55.000")
        app.text_input(key=f"receipt_tax_{revision}").set_value("5.000")
        app.text_input(key=f"receipt_discount_{revision}").set_value("2.000")
        app.text_input(key=f"receipt_total_{revision}").set_value("58.000")
        app.session_state[f"receipt_items_{revision}"] = {
            "edited_rows": {0: {"name": "Kopi susu", "item_price": 25000}},
            "added_rows": [{"name": "Teh", "category": "Minuman", "item_qty": 1, "item_price": 5000, "item_discount": 0}],
            "deleted_rows": [],
        }
        self.button(app, "Terapkan koreksi").click()
        self.run_app(app)
        api.save.assert_not_called()
        self.assertTrue(any("Koreksi diterapkan" in message.value for message in app.success))
        self.assertTrue(any("Total produk setelah diskon item Rp55.000" in caption.value for caption in app.caption))
        draft = app.session_state["receipt_scan"]["draft"]
        self.assertEqual(draft["header"]["invoice_number"], "INV-123")
        self.assertEqual([row["name"] for row in draft["line_items"]], ["Kopi susu", "Teh"])

        self.navigate(app, 1)
        self.navigate(app, 0)
        revision = app.session_state["receipt_scan"]["revision"]
        self.assertEqual(app.text_input(key=f"receipt_total_{revision}").value, "58.000")
        self.button(app, "Simpan struk").click()
        self.run_app(app)
        api.save.assert_called_once()
        data, digest, force = api.save.call_args.args
        self.assertEqual(digest, "test-hash")
        self.assertFalse(force)
        self.assertEqual(data["header"]["store_name"], "Kedai Baru")
        self.assertEqual(data["header"]["invoice_number"], "INV-123")
        self.assertEqual(data["header"]["total_price"], 58000)
        self.assertEqual(data["header"]["discount"], 2000)
        self.assertEqual([item["item_price"] for item in data["line_items"]], [25000, 5000])
        self.assertTrue(app.session_state["receipt_scan"]["saved"])

    def test_engine_label_tracks_successful_reading(self):
        app, api = self.create_app()
        raw = image_bytes()
        app.session_state["receipt_scan"]["upload"] = {"name": "test.png", "mime": "image/png",
            "bytes": raw, "hash": "test-hash", "preview": make_preview(raw)}
        api.extract = Mock(side_effect=[
            {**sample_data(), "engine": "layoutlm"},
            sample_data(),
        ])
        self.run_app(app)
        self.button(app, "Baca struk").click()
        self.run_app(app)
        self.assertTrue(any("Engine yang digunakan: LayoutLMv3 + docTR · Hybrid Pipeline · ML Only" in caption.value for caption in app.caption))
        self.assertFalse(app.metric)

        app.selectbox(key="scan_pref_mode").select("local")
        self.run_app(app)
        self.assertTrue(any("Engine yang digunakan: LayoutLMv3 + docTR" in caption.value for caption in app.caption))
        self.assertEqual(api.extract.call_count, 1)
        self.button(app, "Baca ulang struk").click()
        self.run_app(app)
        self.assertTrue(any("Engine yang digunakan: Ultimate OCR v2 (Local MLLM)" in caption.value for caption in app.caption))
        self.assertFalse(app.metric)

    def test_each_selected_model_runs_one_extraction_with_correct_settings(self):
        app, api = self.create_app()
        raw = image_bytes()
        app.session_state["receipt_scan"]["upload"] = {"name": "test.png", "mime": "image/png",
            "bytes": raw, "hash": "test-hash", "preview": make_preview(raw)}
        self.run_app(app)
        app.slider(key="scan_pref_blur_size").set_value(5)
        app.slider(key="scan_pref_clip_limit").set_value(3.5)
        app.selectbox(key="scan_pref_threshold").select("adaptive")
        self.run_app(app)
        api.extract = Mock(side_effect=[
            {**sample_data(), "engine": engine}
            for engine in ["layoutlm", "layoutlm", "layoutlm", "ultimate_ocr_v2"]
        ])

        for index, mode in enumerate(("fast", "checked", "enhanced", "local")):
            app.selectbox(key="scan_pref_mode").select(mode)
            self.run_app(app)
            self.assertEqual(api.extract.call_count, index)
            app.button(key="read_receipt").click()
            self.run_app(app)
            self.assertEqual(api.extract.call_count, index + 1)
        calls = api.extract.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call.args[0]["bytes"] == raw for call in calls))
        options = [call.args[1] for call in calls]
        self.assertEqual([(item["engine"], item["use_regex"], item["use_llm_gate"]) for item in options], [
            ("layoutlm", False, False), ("layoutlm", True, False),
            ("layoutlm", True, True), ("ultimate_ocr", False, False),
        ])
        for item in options[:3]:
            self.assertEqual((item["use_preprocessing"], item["blur_size"], item["clip_limit"], item["thresh_method"]),
                             (True, 5, 3.5, "adaptive"))
        self.assertFalse(options[3]["use_preprocessing"])
        self.assertEqual(app.session_state["receipt_scan"]["result_mode"], "local")
        self.assertFalse(app.metric)
        self.assertEqual(api.saves, [])
        self.run_app(app)
        self.assertEqual(api.extract.call_count, 4)

    def test_preview_and_financial_values(self):
        raw = image_bytes((1800, 2600))
        with Image.open(BytesIO(make_preview(raw))) as preview:
            self.assertLessEqual(max(preview.size), 1100)
        self.assertEqual(rupiah("92.400"), "Rp92.400")
        self.assertEqual(rupiah(2909.09), "Rp2.909,09")
        data = sample_data()
        rows = data["line_items"]
        rows[0]["item_price"] = None
        with self.assertRaisesRegex(ValueError, "harga satuan"):
            validate_draft(data["header"], data["header"], rows)


class TestAPIClient(unittest.TestCase):
    def test_timeouts_and_bad_responses(self):
        api = ReceiptAPI()
        api.session = Mock()
        api.session.request.side_effect = requests.Timeout()
        with self.assertRaisesRegex(ApiError, "belum terkonfirmasi"):
            api.save({}, "hash")
        api.session.request.side_effect = None
        api.session.request.return_value = Mock(ok=False, status_code=409, reason="Conflict")
        api.session.request.return_value.json.return_value = {"detail": "Duplikat"}
        with self.assertRaises(ApiError) as context:
            api.save({}, "hash")
        self.assertEqual(context.exception.status_code, 409)
        api.session.request.return_value = Mock(ok=False, status_code=413, reason="Content Too Large")
        api.session.request.return_value.json.return_value = {"detail": "Ukuran foto maksimal 20 MB per file."}
        with self.assertRaisesRegex(ApiError, "Ukuran foto maksimal 20 MB") as context:
            api.extract({"name": "test.jpg", "bytes": b"image", "mime": "image/jpeg"}, {"engine": "layoutlm"})
        self.assertEqual(context.exception.status_code, 413)
        api.session.request.return_value = Mock(ok=True)
        api.session.request.return_value.json.return_value = {"data": {"error": "Model gagal"}}
        with self.assertRaises(ApiError):
            api.extract({"name": "test.jpg", "bytes": b"image", "mime": "image/jpeg"}, {"engine": "layoutlm"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
