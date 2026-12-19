"""Klien API untuk halaman Streamlit, dengan penanganan error yang konsisten."""

import os
from urllib.parse import urlsplit

import requests


class ApiError(RuntimeError):
    def __init__(self, message, detail="", status_code=None):
        super().__init__(message)
        self.detail = detail
        self.status_code = status_code


class ReceiptAPI:
    def __init__(self):
        self.base_url = os.getenv("FIN_DOC_API_URL", "http://127.0.0.1:8000").rstrip("/")
        self.session = requests.Session()
        if urlsplit(self.base_url).hostname in ("localhost", "127.0.0.1", "::1"):
            self.session.trust_env = False

    def _request(self, method, path, *, failure, read_timeout=30, timeout_message=None, **kwargs):
        try:
            response = self.session.request(
                method, f"{self.base_url}{path}", timeout=(5, read_timeout), **kwargs
            )
        except requests.Timeout as exc:
            message = timeout_message or "Proses membutuhkan waktu lebih lama dari biasanya. Silakan coba lagi."
            raise ApiError(message, str(exc)) from exc
        except requests.ConnectionError as exc:
            message = timeout_message if method == "DELETE" or path == "/save" else None
            raise ApiError(message or "Layanan belum terhubung. Silakan coba lagi setelah layanan tersedia.", str(exc)) from exc
        except requests.RequestException as exc:
            raise ApiError(failure, str(exc)) from exc

        try:
            body = response.json()
        except ValueError:
            body = None

        if not response.ok:
            detail = body.get("detail") if isinstance(body, dict) else None
            if response.status_code == 409:
                raise ApiError("Struk ini mungkin sudah tersimpan sebelumnya.", str(detail or ""), 409)
            if response.status_code in (400, 413, 422):
                message = detail if isinstance(detail, str) else "Periksa kembali data yang dimasukkan."
                raise ApiError(message, str(detail or ""), response.status_code)
            raise ApiError(failure, str(detail or response.reason), response.status_code)

        if not isinstance(body, dict) or body.get("error"):
            detail = body.get("error") if isinstance(body, dict) else "Format respons tidak valid."
            raise ApiError(failure, str(detail))
        return body

    def extract(self, upload, options):
        failure = "Foto struk belum berhasil dibaca. Coba lagi atau pilih cara baca lain."
        body = self._request(
            "POST", "/extract", failure=failure, read_timeout=600,
            timeout_message="Pembacaan struk melebihi waktu tunggu. Model mungkin masih disiapkan. Silakan coba kembali.",
            files={"file": (upload["name"], upload["bytes"], upload["mime"])}, data=options,
        )
        data = body.get("data")
        if (not isinstance(data, dict) or data.get("error")
                or not isinstance(data.get("header"), dict)
                or not isinstance(data.get("line_items"), list)):
            raise ApiError(failure, str(data.get("error", "Respons hasil pembacaan tidak lengkap."))
                           if isinstance(data, dict) else "Respons hasil pembacaan tidak lengkap.")
        return data

    def save(self, data, image_hash, force_save=False):
        failure = "Struk belum berhasil disimpan. Periksa riwayat sebelum mencoba lagi."
        body = self._request(
            "POST", "/save", failure=failure, read_timeout=180,
            timeout_message="Penyimpanan belum terkonfirmasi. Periksa riwayat struk sebelum mencoba lagi.",
            json={"data": data, "image_hash": image_hash, "force_save": force_save},
        )
        if body.get("status") != "success":
            raise ApiError(failure, str(body.get("message", "Respons penyimpanan tidak lengkap.")))
        return body

    def receipts(self):
        failure = "Riwayat struk belum dapat dimuat. Silakan coba lagi."
        body = self._request("GET", "/receipts", failure=failure)
        records = body.get("data")
        if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
            raise ApiError(failure, "Format riwayat tidak valid.")
        return records

    def delete(self, receipt_id):
        failure = "Struk belum berhasil dihapus. Periksa riwayat sebelum mencoba lagi."
        body = self._request(
            "DELETE", f"/receipts/{receipt_id}", failure=failure, read_timeout=120,
            timeout_message="Penghapusan belum terkonfirmasi. Muat ulang riwayat sebelum mencoba lagi.",
        )
        if body.get("status") != "success":
            raise ApiError(failure, str(body.get("message", "Respons penghapusan tidak lengkap.")))
        return body

    def ask(self, question):
        failure = "Pertanyaan belum berhasil dijawab. Silakan coba lagi."
        body = self._request(
            "POST", "/ask_history", failure=failure, read_timeout=180,
            json={"question": question},
        )
        if not isinstance(body.get("answer"), str) or not body["answer"].strip():
            raise ApiError(failure, "Jawaban dari layanan kosong.")
        return body
