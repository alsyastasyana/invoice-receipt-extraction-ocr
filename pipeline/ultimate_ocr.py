"""
Ultimate OCR v2 Pipeline — Local Multimodal OCR-based receipt extraction.

Diadaptasi dari notebook `Invoice_Receipt_Extraction_Ultimate_OCR.ipynb`.
Logika parsing, regex, dan server llama.cpp dipertahankan sesuai notebook.
Modifikasi hanya seperlunya untuk integrasi ke skema standar project
+ progress bar download + chmod binary + status log.
"""
import atexit
import base64
import hashlib
import importlib.util
import os
import platform
import re
import subprocess
import tarfile
import unicodedata
import zipfile
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from time import perf_counter, sleep

import httpx
import requests
from PIL import Image
from tqdm.auto import tqdm

from pipeline.amounts import amount_or_zero, normalize_amount

# ==========================================
# KONFIGURASI (dari notebook)
# ==========================================
MODEL_ID = "Lucasgitguy-co/Ultimate-OCR-v2"
MODEL_REVISION = "33e2465d7aa3d8facfb9e0d85dea1044a0ce55f6"
MAX_NEW_TOKENS = 768
GGUF_ID = "Lucasgitguy-co/Ultimate-OCR-v2-GGUF"
GGUF_REVISION = "0acae9e76002b49b88305d7ae1350dee2839e45a"
GGUF_MODEL = "Ultimate-OCR-v2-dyn-Q5_K_M.gguf"
LLAMA_RELEASE = "b13171"
LLAMA_ARCHIVE_SHA256 = "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b"
LLAMA_WINDOWS_SHA256 = {
    "x64": "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef",
    "arm64": "ce9979d10ef19cda45ffcec16fe32ccb390ab25b3316ddf2ccf4246cbbd12c98",
}
SERVER_URL = "http://127.0.0.1:39813"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = _PROJECT_ROOT / ".ultimate_ocr"

# ==========================================
# MANAJEMEN SERVER
# ==========================================
_ocr_server = None
_ocr_client = None


def _download_cached(url, target):
    """Download dengan progress bar tqdm. Kalau file sudah ada, langsung pakai cache."""
    target = Path(target).resolve()
    if target.is_file():
        size_mb = target.stat().st_size / 1e6
        print(f"   ✓ [cache] {target.name} ({size_mb:.1f} MB) sudah tersedia")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"   ⬇️  Download: {target.name}")
    print(f"      from: {url}")
    try:
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with partial.open("wb") as f, tqdm(
                total=total if total > 0 else None,
                unit="B", unit_scale=True, unit_divisor=1024,
                desc=target.name, ncols=80
            ) as bar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
        partial.replace(target)
        print(f"   ✓ Selesai: {target.name} ({target.stat().st_size/1e6:.1f} MB)")
        return target
    except Exception as e:
        print(f"   ❌ Gagal download {target.name}: {e}")
        if partial.is_file():
            partial.unlink(missing_ok=True)
        raise


def _download_hf(repo, revision, filename, cache_dir=CACHE_DIR, dataset=False):
    prefix = "datasets/" if dataset else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{filename}"
    return _download_cached(url, Path(cache_dir) / filename)


def _get_thread_count():
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_count = os.cpu_count()
    return min(4, cpu_count or 1)


def _prepare_llama_server(cache):
    is_windows = platform.system() == "Windows"
    if is_windows:
        arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        archive_name = f"llama-{LLAMA_RELEASE}-bin-win-cpu-{arch}.zip"
        expected_digest = LLAMA_WINDOWS_SHA256[arch]
        # Pisahkan binary dan DLL Windows dari cache binary Linux.
        binary_dir = cache / f"llama-{LLAMA_RELEASE}-win-cpu-{arch}"
        executable = next(binary_dir.rglob("llama-server.exe"), binary_dir / "llama-server.exe")
    else:
        archive_name = f"llama-{LLAMA_RELEASE}-bin-ubuntu-x64.tar.gz"
        expected_digest = LLAMA_ARCHIVE_SHA256
        binary_dir = cache / f"llama-{LLAMA_RELEASE}"
        executable = binary_dir / "llama-server"

    # 1. Unduh / siapkan binary llama-server
    if not executable.is_file():
        print("\n[1/4] Menyiapkan binary llama-server...")
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{archive_name}"
        archive = _download_cached(url, cache / archive_name)
        print("   Verifikasi checksum SHA256...")
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected_digest:
            raise RuntimeError("Checksum unduhan llama.cpp tidak cocok.")
        print("   Ekstrak archive...")
        if is_windows:
            with zipfile.ZipFile(archive) as package:
                package.extractall(binary_dir)
            executable = next(binary_dir.rglob("llama-server.exe"), executable)
        else:
            with tarfile.open(archive, "r:gz") as package:
                package.extractall(cache, filter="data")
        if not executable.is_file():
            raise RuntimeError(f"Binary llama-server tidak ditemukan setelah ekstraksi {archive_name}.")
        if not is_windows:
            os.chmod(executable, os.stat(executable).st_mode | 0o111)
        archive.unlink()
        print("   ✓ Binary llama-server siap (executable)")
    else:
        print("\n[1/4] Binary llama-server sudah ada di cache ✓")

    return executable


def _start_ocr_server(cache_dir=CACHE_DIR):
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    executable = _prepare_llama_server(cache)

    # 2. Unduh model GGUF
    print("\n[2/4] Menyiapkan model Ultimate OCR v2 (GGUF)...")
    model_path = _download_hf(GGUF_ID, GGUF_REVISION, GGUF_MODEL, cache)
    projector_path = _download_hf(GGUF_ID, GGUF_REVISION, "mmproj.gguf", cache)

    # 3. Jalankan llama-server
    print("\n[3/4] Menjalankan llama-server (loading model ke RAM)...")
    log_path = cache / "llama.log"
    threads = _get_thread_count()
    command = [
        str(executable), "-m", str(model_path), "--mmproj", str(projector_path),
        "--host", "127.0.0.1", "--port", "39813", "-ngl", "0",
        "-c", "4096", "-np", "1", "-t", str(threads), "--jinja",
    ]
    with log_path.open("w") as logs:
        process = subprocess.Popen(command, cwd=executable.parent, stdout=logs, stderr=subprocess.STDOUT)
    atexit.register(process.terminate)

    # 4. Tunggu server sehat
    print("[4/4] Menunggu server siap (bisa 30-180 detik pertama kali)...")
    with httpx.Client(base_url=SERVER_URL, timeout=2, trust_env=False) as client:
        deadline = perf_counter() + 180
        last_report = perf_counter()
        while perf_counter() < deadline and process.poll() is None:
            try:
                if client.get("/health").status_code == 200:
                    print(f"   ✓ Server siap di {SERVER_URL}")
                    return process
            except httpx.RequestError:
                pass
            if perf_counter() - last_report > 10:
                print(f"   ... masih menunggu ({int(perf_counter() - (deadline-180))}s)")
                last_report = perf_counter()
            sleep(1)

    process.terminate()
    raise RuntimeError(f"Ultimate OCR gagal dimuat dalam 180s. Periksa log {log_path}.")


def _ensure_ocr_server():
    global _ocr_server
    if _ocr_server is not None and _ocr_server.poll() is None:
        return _ocr_server
    try:
        with httpx.Client(base_url=SERVER_URL, timeout=2, trust_env=False) as client:
            if client.get("/health").status_code == 200:
                print("   ✓ Server Ultimate OCR sudah berjalan di port 39813")
                return None
    except Exception:
        pass
    _ocr_server = _start_ocr_server()
    return _ocr_server


# ==========================================
# KLIEN OCR
# ==========================================
class UltimateOCR:
    def __init__(self, server_url=SERVER_URL, helper_path=None):
        if helper_path is None:
            print("   ⬇️  Menyiapkan helper mirage_ocr.py...")
            helper_path = _download_hf(MODEL_ID, MODEL_REVISION, "mirage_ocr.py")
        spec = importlib.util.spec_from_file_location("ultimate_ocr_reference", helper_path)
        self.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.helper)
        self.client = httpx.Client(base_url=server_url, timeout=300, trust_env=False)

    def read(self, image):
        with BytesIO() as buffer:
            self.helper.prepare_image(image).save(buffer, format="PNG")
            b64_image = base64.b64encode(buffer.getvalue()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
            {"type": "text", "text": self.helper.PROMPTS["text"]},
        ]
        response = self.client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": content}],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        response.raise_for_status()
        output = response.json()["choices"][0]
        return (output["message"].get("content") or "").strip(), output["finish_reason"] == "length"


def _get_ocr_client():
    global _ocr_client
    if _ocr_client is None:
        _ensure_ocr_server()
        _ocr_client = UltimateOCR()
    return _ocr_client


# ==========================================
# PARSER STRUK (aturan baris dan pola untuk nominal/label)
# ==========================================
AMOUNT = r"(?<![\w.,])(?:\(\s*)?[+-]?\s*(?:(?:Rp\.?|IDR)\s*)?\d+(?:[.,]\d+)*(?:\s*\))?(?![\w.,%])"
AMOUNT_TOKEN = re.compile(AMOUNT, re.IGNORECASE)
END_AMOUNT = re.compile(rf"(?P<amount>{AMOUNT})\s*$", re.IGNORECASE)
FINAL_TOTAL = re.compile(r"^(?:grand[ .-]*total|total\s+(?:bayar|tagihan|akhir|pembayaran|amount)|amount\s+due|net[ .-]*total)\b", re.IGNORECASE)
ITEM_HEADER = re.compile(r"\b(?:qty|quantity|items?|menu|produk|product|deskripsi|description)\b", re.IGNORECASE)
ITEM_COLUMN = re.compile(r"\b(?:qty|quantity|harga|price|amount|jumlah|total|item)\b", re.IGNORECASE)
METADATA = re.compile(
    r"^(?:alamat|address|jl\.?|jalan|no\.?\s*(?:struk|nota|invoice|faktur|tel|hp)|"
    r"telp?|phone|fax|npwp|tanggal|date|waktu|time|jam|cashier|kasir|"
    r"receipt|invoice|struk|order|table|meja|customer|pelanggan|www\.|"
    r"thank\s+you|terima\s+kasih|buka|promo|"
    r"lt\.?|basement|kec\.?|kab\.?|chk|check|bon|tip:?|dine\s*in|take\s*away|"
    r"telepon|whatsapp|user|sales\s+type|member|facebook|instagram|twitter)\b",
    re.IGNORECASE,
)

# Khusus OCR satu baris: frasa yang mungkin menempel pada awal item berikutnya.
# Urutkan frasa yang lebih lengkap sebelum kata tunggal.
INLINE_CONTINUATIONS = (
    "french fries dan salad", "french fries", "cabe ijo", "cabe merah", "cabe hijau",
    "teriyaki saos", "teriyaki sauce", "rice", "cabe", "tepung", "teriyaki",
    "saos", "sauce", "sambal", "salad", "kuah", "extra", "tambahan", "add",
    "original", "special", "spicy", "pedas", "manis", "asin", "gurih",
)

# Satu pola per bentuk kuantitas eksplisit, misalnya x2, 2x, atau Kopi x2.
QUANTITY_PREFIX_PATTERNS = (
    r"^[x×*]\s*(\d+)\s*",
    r"^(\d+)\s*[x×*]\s*",
)
QUANTITY_SUFFIX_PATTERNS = (
    r"\s+[x×*]\s*(\d+)$",
    r"\s+(\d+)\s*[x×*]$",
)

DISCOUNT_LINE = re.compile(
    r"^(?:hemat|diskon|discount|voucher|potongan|disc|promo|pengurangan)\b",
    re.IGNORECASE,
)


SKIP_ALWAYS = re.compile(
    r"^(?:"
    r"no\.?\s+\w+\s*[:.]|"
    r"npwp\b|"
    r"(?:table|meja|customer|pelanggan|cashier|kasir|chk|check|bon|pax|guest|"
    r"order|invoice|struk|nota|faktur|receipt|tip)\s*[:.]"
    r")\s*",
    re.IGNORECASE,
)

SUMMARY_OTHER = re.compile(
    r"^(?:service(?:\s+charge)?|svc|layanan|discount|diskon|cash|tunai|"
    r"kembali(?:an)?|change|kredit|debit|credit|rounding|pembulatan|"
    r"payment|pembayaran|paid|bayar|dpp|total\s+(?:item|qty|barang)|"
    r"total\s+(?:discount|diskon|disc)|"
    r"tax\s+(?:and|dan|&)\s+service|tax\+service)\b",
    re.IGNORECASE,
)

FIELD_PATTERNS = {
    "subtotal": r"(?:sub[ .-]*(?:total|ttl)\b|jumlah\s+sebelum\s+pajak\b|"
                r"total\s+(?:sebelum\s+pajak|harga)\b|items?\s*:\s*\d+)\s*:?\s*",
    "tax": r"(?:\d+(?:[.,]\d+)?\s*%\s*)?(?:pajak|ppn|pb[ .-]*[1i]|vat|tax|p\.?b\.?j\.?t\.?)\b(?!\s*(?:[+&]|\s+(?:and|dan|incl|included|invoice|id|no)\b))",
    "total": r"total\b(?!\s+(?:items?|qty|quantity|pajak|ppn|tax|diskon|discount|disc|cash|tunai|barang|harga|service|sebelum|kembali(?:an)?)\b)|jumlah\b(?!\s+(?:item|barang|qty|sebelum)\b)",
    "discount": r"(?:total\s+)?(?:discount|diskon|disc|hemat|potongan)\b",
}


MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def _to_iso_date(raw: str) -> str:
    """Ubah tanggal format Indonesia ke YYYY-MM-DD untuk UI."""
    if not raw:
        return raw
    s = str(raw).strip().upper().replace("'", "")
    if s in ("UNKNOWN", "-"):
        return raw

    # "3 DEC 26" atau "26 NOVEMBER 2026"
    m = re.match(r"^(\d{1,2})\s+([A-Z]+)\s+(\d{2,4})$", s)
    if m:
        day = int(m.group(1))
        mon = MONTH_MAP.get(m.group(2)[:3])
        year = int(m.group(3))
        if mon:
            if year < 100:
                year += 2000 if year < 70 else 1900
            if 1 <= day <= 31:
                return f"{year:04d}-{mon:02d}-{day:02d}"

    # "07-12-2026" / "07/12/26" (DD-MM-YYYY)
    m = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", s)
    if m:
        day, mon, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000 if year < 70 else 1900
        if 1 <= day <= 31 and 1 <= mon <= 12:
            return f"{year:04d}-{mon:02d}-{day:02d}"

    return raw


TOTAL_DISCOUNT_LINE = re.compile(
    r"^(?:total\s+)?(?:discount|diskon|disc|hemat|potongan)\b",
    re.IGNORECASE,
)


def normalize_name(value):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(value)).casefold())
    return " ".join(words)


def clean_line(line):
    line = unicodedata.normalize("NFKC", line)
    line = re.sub(r"^\s*(?:[|>*#]+\s*|[-•]\s+)", "", line)
    return re.sub(r"\s+", " ", line).strip(" |*")


def money_after_label(lines, index, label_end, lookahead=3):
    tail = lines[index][label_end:].strip(" :.=|*")
    tail = re.sub(r"\(\s*\d+(?:[.,]\d+)?\s*%\s*\)|\d+(?:[.,]\d+)?\s*%", "", tail)
    values = list(AMOUNT_TOKEN.finditer(tail))
    if values:
        return normalize_amount(values[-1].group())
    # Lookahead: karena model kadang menaruh nilai di baris setelah label
    if not re.search(r"[\w%]", tail):
        for j in range(1, lookahead + 1):
            if index + j < len(lines):
                candidate = lines[index + j].strip()
                if AMOUNT_TOKEN.fullmatch(candidate):
                    return normalize_amount(candidate)
    return None

#===============================================================================



def _split_quantity(name, allow_plain=False, *, prefix_only=False):
    """Pisahkan kuantitas dari nama. Format tanpa x hanya untuk kolom item."""
    patterns = QUANTITY_PREFIX_PATTERNS if prefix_only else QUANTITY_PREFIX_PATTERNS + QUANTITY_SUFFIX_PATTERNS
    for pattern in patterns:
        match = re.search(pattern, name, re.IGNORECASE)
        if match and int(match.group(1)) > 0:
            return (name[:match.start()] + name[match.end():]).strip(), int(match.group(1))

    # Struk tabel sering menulis '2 Kopi' atau 'Kopi 2' tanpa tanda x.
    words = name.split()
    if allow_plain and len(words) > 1:
        first = words[0].rstrip(".")
        last = words[-1]
        if last.isdecimal() and len(last) <= 2 and int(last) > 0:
            return " ".join(words[:-1]), int(last)
        if first.isdecimal() and len(first) <= 2 and int(first) > 0:
            return " ".join(words[1:]), int(first)
    return name, None


def _join_item_name(name, continuation):
    """Gabungkan potongan teks tanpa mengulang nama yang sudah lengkap."""
    first = normalize_name(name)
    second = normalize_name(continuation)
    if f" {first} " in f" {second} ":
        return continuation
    if f" {second} " in f" {first} ":
        return name
    first_words = name.casefold().split()
    second_words = continuation.casefold().split()
    for overlap in range(min(len(first_words), len(second_words)), 0, -1):
        if first_words[-overlap:] == second_words[:overlap]:
            return " ".join([name, *continuation.split()[overlap:]])
    return f"{name} {continuation}".strip()


def _remove_unit_price(name, line_price, quantity):
    """Kenali kolom harga satuan sebelum jumlah akhir, termasuk angka polos."""
    unit_match = END_AMOUNT.search(name)
    if not unit_match:
        return name
    unit_price = normalize_amount(unit_match["amount"])
    candidate = name[:unit_match.start()].strip()
    _, column_quantity = _split_quantity(candidate, allow_plain=True)
    qty = quantity or column_quantity
    if unit_price is not None and qty and Decimal(unit_price) * qty == Decimal(line_price):
        return candidate
    return name


def extract_items(lines, summary_index, reconstructed_lines=False):
    items = []
    item_lines = lines[:summary_index]
    header = next(
        (index for index, line in enumerate(item_lines)
         if ITEM_HEADER.match(line) and len(ITEM_COLUMN.findall(line)) >= 2),
        None,
    )
    if header is not None:
        item_lines = item_lines[header + 1:]

    pending_name = ""
    pending_qty = None
    can_continue = False
    for index, line in enumerate(item_lines):
        # Diskon produk adalah nominal tersendiri, bukan bagian nama produk.
        if DISCOUNT_LINE.match(line) and not SUMMARY_OTHER.match(line):
            discount = END_AMOUNT.search(line)
            if discount:
                disc_val = normalize_amount(discount["amount"])
                if disc_val is not None and items:
                    items[-1]["discount"] = float(disc_val)
            continue

        # OCR satu baris kadang menempelkan DINE IN pada item pertama.
        line = re.sub(r"^(?:dine\s*in|take\s*away|takeaway|take\s*out)\s+",
                      "", line, flags=re.IGNORECASE).strip()
        if (SKIP_ALWAYS.match(line) or SUMMARY_OTHER.match(line) or METADATA.match(line)
                or re.match(FIELD_PATTERNS["tax"], line, re.IGNORECASE)
                or re.search(r"\d\s*[:/]\s*\d", line)
                or not any(c.isalnum() for c in line)):
            pending_name, pending_qty = "", None
            can_continue = False
            continue

        # Cek prefix sebelum harga, sedangkan suffix baru diperiksa setelah harga
        # diambil agar 'Kopi 2 x 40000' tidak dianggap memiliki kuantitas 40000.
        line, explicit_qty = _split_quantity(line, prefix_only=True)
        price = END_AMOUNT.search(line)
        captured_price = normalize_amount(price["amount"]) if price else None
        name = line[:price.start()].strip() if captured_price is not None else line

        # Contoh: 'Kopi 2' / '40.000' (jumlah dan harga berada di baris berbeda).
        if index + 1 < len(item_lines) and AMOUNT_TOKEN.fullmatch(item_lines[index + 1]):
            short_number = price and price["amount"].strip().isdecimal() and len(price["amount"].strip()) <= 2
            if captured_price is None or (name and short_number):
                captured_price = normalize_amount(item_lines[index + 1])
                name = line

        if captured_price is None:
            if explicit_qty is None and not can_continue and pending_qty is None:
                line, explicit_qty = _split_quantity(line)
            if explicit_qty is not None:
                pending_name, pending_qty = line, explicit_qty
                can_continue = False
            elif pending_qty is not None or pending_name:
                pending_name = _join_item_name(pending_name, line) if pending_name else line
            elif can_continue and any(c.isalpha() for c in line):
                items[-1]["name"] = _join_item_name(items[-1]["name"], line)
            elif header is not None and not items and any(c.isalpha() for c in line):
                pending_name = line
            continue

        name = _remove_unit_price(name, captured_price, explicit_qty)
        qty = explicit_qty
        if qty is None:
            name, qty = _split_quantity(name, allow_plain=pending_qty is None)
        name = name.strip(" |:-")

        # Item dengan kuantitas eksplisit dapat dimulai sebelum baris yang memuat harga.
        if pending_qty is not None and qty is None:
            name = _join_item_name(pending_name, name) if pending_name and name else pending_name or name
            qty = pending_qty
        elif pending_name and pending_qty is None and (explicit_qty is None or not name):
            name = _join_item_name(pending_name, name) if name else pending_name
        if not name or not any(c.isalpha() for c in name):
            continue
        pending_name, pending_qty = "", None

        if ITEM_HEADER.fullmatch(name) or re.fullmatch(r"(?:rp|idr)", name, re.IGNORECASE):
            continue
        if re.search(r"\btotal\s*\(?\d*\s*(?:items?\b|[0-9])", name, re.IGNORECASE):
            continue

        # Bila OCR aslinya satu baris, sambungan mungkin masih menempel pada item baru.
        if reconstructed_lines and can_continue and explicit_qty is None:
            for phrase in INLINE_CONTINUATIONS:
                if name.casefold().startswith(phrase + " "):
                    items[-1]["name"] = _join_item_name(items[-1]["name"], name[:len(phrase)])
                    name = name[len(phrase):].strip()
                    break

        # price tetap nominal total baris seperti yang tercetak pada struk.
        items.append({"name": name, "qty": qty or 1, "price": captured_price, "discount": 0.0})
        can_continue = True
    return items







#tambahan==================================================================================
def _reinsert_linebreaks(text: str) -> str:
    """
    Ultimate OCR kadang mengeluarkan semua teks dalam satu baris panjang.
    Parser kita berbasis baris, jadi kita sisipkan newline sebelum
    kata kunci penting, nominal uang, dan setelah pola "<qty> <harga>".
    Jika teks sudah multi-baris, tidak diubah.
    """
    if "\n" in text.strip():
        return text

    # Kenali awal item bertanda x2/2x sebelum memisahkan nominal dan angka biasa.
    text = re.sub(r"\b(x)\s+(\d+)\b", r"\1\2", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)\s+(x)(?=\s+[A-Za-z])", r"\1\2", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?=(?:[x×]\d+|\d+[x×])\s*[A-Za-z])", "\n", text, flags=re.IGNORECASE)

    keywords = (
        r"Sub\s*Total", r"Subtotal", r"Grand\s*Total", r"Total", r"Tax", r"PPN",
        r"PB[-\s]?1", r"Payment", r"Pembayaran", r"Change\s*Due", r"Kembalian",
        r"Cash", r"Tunai", r"QR\s*Mandiri", r"QRIS", r"Dine\s*In", r"Take\s*Away",
        r"THANK\s*YOU", r"Terima\s*Kasih", r"CHK", r"Tip:", r"Jl\.", r"Lt\b",
        r"Check\s*Closed", r"Harga\s+sudah", r"Pembelian\s+Anda", r"Hotline",
        r"Delivery", r"More\s*Info", r"APP\s*DELIVERY", r"SCAN\s*ME",
        r"Date\s*:", r"Receipt\s*No", r"Cashier", r"No\s*Customer",
        r"ITEMS\s*:", r"Before\s*Rounding", r"Rounding", r"BRI\s*QRIS",
    )
    pattern = r"\s+(?=(?:" + "|".join(keywords) + r")\b)"
    text = re.sub(pattern, "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?=(?:IDR|Rp\.?)\s?\d)", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?=\d{3,}(?:[.,]\d+)?\b)", "\n", text)
    text = re.sub(r"\s+(?=\d{1,2}\s+[A-Za-z])", "\n", text)

    # PERBAIKAN: gunakan capture group, BUKAN variable-width look-behind.
    # Split setelah pola "<qty> <harga>" (mis. "43,637") agar tiap item punya baris sendiri.
    text = re.sub(r"(\d{1,3}[.,]\d{3})\s+(?=[A-Za-z])", r"\1\n", text)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


#=========================================================================================


def parse_receipt(text, *, reconstructed_lines=False):
    lines = [line for raw in text.splitlines() if (line := clean_line(raw))]
    amounts = dict.fromkeys(FIELD_PATTERNS)
    summary_index = len(lines)
    final_total = None

    # ── FIX: Hanya field yang benar-benar "penanda ringkasan" yang boleh
    # memotong rentang item. Discount inline (HEMAT/DISKON per item)
    # TIDAK boleh memotong, karena ia bagian dari daftar item.
    BOUNDARY_FIELDS = {"subtotal", "total"}

    for index, line in enumerate(lines):
        final_label = FINAL_TOTAL.match(line)
        if final_label:
            amount = money_after_label(lines, index, final_label.end())
            if amount is not None:
                final_total = amount
                summary_index = min(summary_index, index)
            continue

        for field, pattern in FIELD_PATTERNS.items():
            label = re.match(pattern, line, re.IGNORECASE)
            if not label:
                continue
            amount = money_after_label(lines, index, label.end())
            if amount is not None:
                if amounts[field] is None:
                    amounts[field] = amount
                if field in BOUNDARY_FIELDS:      # ← FIX: hanya boundary field
                    summary_index = min(summary_index, index)
            break

    if final_total is not None:
        amounts["total"] = final_total

    # Fallback: banyak struk retail (J.CO, Indomaret) tidak menulis
    # label "Total" eksplisit — hanya "Subtotal" yang jadi nominal akhir.
    if amounts.get("total") is None and amounts.get("subtotal") is not None:
        amounts["total"] = amounts["subtotal"]

    items = extract_items(lines, summary_index, reconstructed_lines=reconstructed_lines)
    return {"items": items, **amounts}





# ==========================================
# WRAPPER — Skema Standar Project
# ==========================================
def parsed_items_to_line_items(parsed_items):
    """Ubah total per baris menjadi harga satuan sesuai skema UI dan database."""
    line_items = []
    for item in parsed_items:
        qty = item.get("qty") or 1
        line_items.append({
            "name": item.get("name", "Unknown"),
            "category": "Lainnya",
            "item_qty": qty,
            "item_price": amount_or_zero(item.get("price")) / qty,
            "item_discount": abs(amount_or_zero(item.get("discount"))),
        })
    return line_items


def _extract_store_name(text):
    lines = [clean_line(l) for l in text.splitlines() if clean_line(l)]
    for line in lines:
        if METADATA.match(line):
            continue
        if not any(c.isalpha() for c in line):
            continue
        # Coba ambil brand sebelum indikator alamat/mall (even if line panjang)

        brand = re.split(
            r"\s+(?:Metropolitan|Mall|Plaza|Square|Jl\.|Jalan|Lt\.?|Basement|"
            r"Bekasi|Jakarta|Bandung|Surabaya|Tangerang|Depok|Semarang|Tip:|Telp?|"
            r"CHK|No\.?|Date\s*:|Receipt\s*No)\b",
            line, maxsplit=1, flags=re.IGNORECASE,
        )[0].strip()
        
        if brand and 2 <= len(brand) <= 40:
            brand = re.sub(r"\s*/\s*0\d{7,}\s*$", "", brand).strip()
            brand = re.sub(r"^(?:PT|CV|UD|TBK|PERSERO|PERUM)\s+", "", brand, flags=re.IGNORECASE).strip()
            return brand    

    return "Unknown Store"



def _extract_receipt_date(text):
    """
    Cari tanggal transaksi (bukan tanggal pajak/pengukuhan/NPWP).
    Skor berdasarkan konteks: 'Date:/Tanggal:', 'CHK', 'Dine In', 'HH:MM'.
    Penalti jika dekat 'PENGUKUHAN', 'NPWP', 'REGISTRATION'.
    """
    upper = text.upper()
    candidates = []
    for m in re.finditer(
        r"\b(\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+'?\d{2,4})\b",
        upper,
    ):
        candidates.append(m)
    for m in re.finditer(r"\b(\d{2}[-/]\d{2}[-/]\d{2,4})\b", upper):
        candidates.append(m)

    if not candidates:
        return "Unknown"

    best_score, best_match = -999999, None
    for m in candidates:
        before = upper[max(0, m.start() - 80):m.start()]
        after = upper[m.end():m.end() + 80]
        window = before[-40:] + " " + after[:40]

        score = 0
        if re.search(r"(?:DATE|TANGGAL|TGL)\s*[:.]?\s*$", before):
            score += 5
        if re.search(r"\b(CHK|RECEIPT|STRUK|INVOICE|NO\.?|TRANS)\b", window):
            score += 3
        if re.search(r"\b(DINE\s*IN|TAKE\s*AWAY|TAKEAWAY|TAKE\s*OUT)\b", window):
            score += 2
        if re.search(r"\b\d{1,2}:\d{2}\b", window):
            score += 2
        if re.search(r"PENGUKUHAN|NPWP|REGISTRATION", before[-80:]):
            score -= 10

        if score > best_score:
            best_score = score
            best_match = m

    return best_match.group(1) if best_match else "Unknown"





def extract_with_ultimate_ocr(image: Image.Image) -> dict:
    """
    Entry point utama untuk engine Ultimate OCR v2.

    Alur:
      1. Ultimate OCR (llama.cpp + GGUF) membaca gambar → raw text
      2. Normalisasi baris (karena model sering output 1 baris panjang)
      3. parse_receipt() → {items, subtotal, tax, total, discount}
      4. Mapping ke skema standar project: header + line_items
      5. Normalisasi tanggal ke format ISO YYYY-MM-DD agar konsisten dengan UI
    """
    try:
        ocr = _get_ocr_client()
        text, hit_limit = ocr.read(image)

        # Normalisasi: sisipkan newline agar parser berbasis baris bisa bekerja
        normalized_text = _reinsert_linebreaks(text)

        # Gunakan susunan baris asli jika tersedia; aturan frasa hanya untuk OCR satu baris.
        parsed = parse_receipt(normalized_text, reconstructed_lines="\n" not in text.strip())
        line_items = parsed_items_to_line_items(parsed.get("items", []))

        # ── Header: hitung subtotal fallback bila struk tidak menulis "Subtotal" ──
        def _to_float(v):
            try:
                return float(str(v).replace(",", "."))
            except Exception:
                return 0.0

        subtotal = parsed.get("subtotal")
        total = parsed.get("total")
        discount = parsed.get("discount")

        # Jika subtotal kosong/0 tapi ada total + discount → subtotal = total + |discount|
        if (subtotal in (None, "", "0", 0)) and total and discount:
            sub_val = _to_float(total) + abs(_to_float(discount))
            subtotal = str(int(sub_val)) if sub_val == int(sub_val) else str(sub_val)
        if not subtotal:
            subtotal = total or "0"

        # ── Normalisasi tanggal ke YYYY-MM-DD (format UI) ──
        raw_date = _extract_receipt_date(text)
        iso_date = _to_iso_date(raw_date)

        # ── Bersihkan store_name dari nomor telepon di ujung ──
        store_name = _extract_store_name(normalized_text)
        store_name = re.sub(r"\s*/\s*0\d{7,}\s*$", "", store_name).strip()

        header = {
            "store_name": store_name,
            "receipt_date": iso_date,
            "total_price": total or "0",
            "tax_price": parsed.get("tax") or "0",
            "subtotal": subtotal or "0",
        }

        return {
            "header": header,
            "line_items": line_items,
            "engine": "ultimate_ocr_v2",
            "raw_ocr_text": text,
            "hit_token_limit": hit_limit,
        }
    except Exception as e:
        return {"error": f"Ultimate OCR gagal: {str(e)}"}
