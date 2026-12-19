import sqlite3
import json
import hashlib
import time
from datetime import datetime
from pathlib import Path
from pipeline.amounts import amount_or_zero

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "runtime" / "receipts.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)  # pastikan folder ada



import re as _re_date

_MONTH_ABBR = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    "JANUARI": 1, "FEBRUARI": 2, "MARET": 3, "APRIL": 4, "MEI": 5, "JUNI": 6,
    "JULI": 7, "AGUSTUS": 8, "SEPTEMBER": 9, "OKTOBER": 10, "NOVEMBER": 11, "DESEMBER": 12,
}


def normalize_date_iso(raw) -> str:
    """
    Normalisasi berbagai format tanggal → YYYY-MM-DD.
    Mendukung:
      - '20261203'           → '2026-12-03'
      - '03-12-2026' / '03/12/26' / '03.12.26' → '2026-12-03'
      - '3 Dec 26' / '26 November 2026' → '2026-11-26'
      - '2026-12-07'         → tetap
    Jika gagal, return 'Unknown'.
    """
    if not raw:
        return "Unknown"
    s = str(raw).strip().upper().replace("'", "")
    if s in ("UNKNOWN", "-"):
        return "Unknown"

    # Sudah ISO YYYY-MM-DD
    m = _re_date.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        return s

    # Compact YYYYMMDD
    m = _re_date.match(r"^(\d{4})(\d{2})(\d{2})$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    # DD-MM-YYYY / DD/MM/YY / DD.MM.YY
    m = _re_date.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    # DD Month YYYY / D Mon YY
    m = _re_date.match(r"^(\d{1,2})\s+([A-Z]+)\s+(\d{2,4})$", s)
    if m:
        d = int(m.group(1))
        mo = _MONTH_ABBR.get(m.group(2)[:3]) or _MONTH_ABBR.get(m.group(2))
        y = int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        if mo and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    return "Unknown"


def get_conn():
    return sqlite3.connect(str(DB_PATH))


def _migrate_line_items(conn):
    """Migrasi: baca json_data lama → isi tabel line_items."""
    c = conn.cursor()
    c.execute("SELECT id, json_data FROM receipts")
    rows = c.fetchall()
    for rid, json_str in rows:
        try:
            data = json.loads(json_str)
        except Exception:
            continue
        for item in (data.get("line_items") or []):
            c.execute(
                """INSERT INTO line_items
                   (receipt_id, name, category, item_qty, item_price, item_discount)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    rid,
                    item.get("name", ""),
                    item.get("category", "Lainnya"),
                    int(item.get("item_qty") or 1),
                    float(item.get("item_price") or 0.0),
                    abs(float(item.get("item_discount") or 0.0)),
                ),
            )
    conn.commit()


def init_db():
    conn = get_conn()
    c = conn.cursor()

    # receipts
    c.execute("""CREATE TABLE IF NOT EXISTS receipts
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  store_name TEXT,
                  receipt_date TEXT,
                  upload_date TEXT,
                  total_price REAL,
                  json_data TEXT,
                  data_signature TEXT,
                  image_hash TEXT)""")

    # line_items (normalized)
    c.execute("""CREATE TABLE IF NOT EXISTS line_items
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  receipt_id INTEGER NOT NULL,
                  name TEXT,
                  category TEXT,
                  item_qty INTEGER,
                  item_price REAL,
                  item_discount REAL,
                  FOREIGN KEY (receipt_id) REFERENCES receipts(id) ON DELETE CASCADE)""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_line_items_receipt ON line_items(receipt_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_line_items_category ON line_items(category)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_receipts_date ON receipts(receipt_date)")

    conn.commit()

    # Auto-migrasi (hanya sekali, jika line_items kosong tetapi receipts ada)
    c.execute("SELECT COUNT(*) FROM receipts")
    n_receipts = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM line_items")
    n_items = c.fetchone()[0]
    if n_receipts > 0 and n_items == 0:
        print("🔄 Migrasi line_items dari JSON lama...")
        _migrate_line_items(conn)
        print("✅ Migrasi line_items selesai.")

    conn.close()


def save_receipt(data: dict, image_hash: str = None, force_save: bool = False):
    """
    Menyimpan ke DB. Return (success: bool, msg: str, new_id: int|None).
    Juga menulis ke tabel line_items.

    Perbaikan:
    - Sinkronisasi receipt_date (ISO) ke header sebelum json.dumps
      → agar kolom SQLite & JSON konsisten.
    - Konversi numerik line_items defensif (_safe_float).
    - Explicit rollback jika terjadi exception.
    """
    header = data.get("header", {}) or {}
    store_name = str(header.get("store_name", "Unknown"))

    # Normalisasi tanggal (bisa jadi 'Unknown' jika gagal parse)
    receipt_date = normalize_date_iso(header.get("receipt_date", "Unknown"))

    # ── PERBAIKAN UTAMA: sinkronkan tanggal ke header sebelum serialize ──
    header["receipt_date"] = receipt_date
    data["header"] = header

    upload_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    total_price = amount_or_zero(header.get("total_price"), strict=True)
    header["total_price"] = total_price
    for key in ("tax_price", "subtotal", "discount"):
        if header.get(key) not in (None, ""):
            header[key] = amount_or_zero(header[key], strict=True)

    new_items = data.get("line_items", []) or []
    for item in new_items:
        item["item_price"] = amount_or_zero(item.get("item_price"), strict=True)
        item["item_discount"] = abs(amount_or_zero(item.get("item_discount"), strict=True))
    item_count = len(new_items)

    init_db()
    conn = get_conn()
    c = conn.cursor()

    # ── Duplicate check (tidak berubah) ──
    if not force_save:
        if image_hash:
            c.execute("SELECT id FROM receipts WHERE image_hash = ?", (image_hash,))
            if c.fetchone():
                conn.close()
                return False, "Gambar struk ini persis sama dengan yang sudah pernah di-upload.", None

        c.execute("SELECT json_data FROM receipts")
        all_receipts = c.fetchall()
        new_item_names = {
            str(i.get("name", "")).lower().strip()
            for i in new_items if i.get("name")
        }

        for row in all_receipts:
            try:
                existing_data = json.loads(row[0])
            except Exception:
                continue
            ex_header = existing_data.get("header", {}) or {}
            ex_total = amount_or_zero(ex_header.get("total_price"))

            if abs(total_price - ex_total) < 1.0:
                ex_items = existing_data.get("line_items", []) or []
                ex_item_names = {
                    str(i.get("name", "")).lower().strip()
                    for i in ex_items if i.get("name")
                }
                if new_item_names and ex_item_names:
                    inter = new_item_names.intersection(ex_item_names)
                    sim = len(inter) / max(len(new_item_names), len(ex_item_names))
                    if sim >= 0.40:
                        conn.close()
                        return False, f"Struk ini terdeteksi {sim*100:.0f}% mirip dengan struk sebelumnya.", None

    # ── Serialize (tanggal sudah dinormalisasi karena header sudah di-sync) ──
    json_str = json.dumps(data, sort_keys=True)
    data_signature = hashlib.md5(
        f"{total_price}_{item_count}_{time.time()}".encode()
    ).hexdigest()

    new_id = None
    try:
        c.execute(
            """INSERT INTO receipts
               (store_name, receipt_date, upload_date, total_price, json_data, data_signature, image_hash)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (store_name, receipt_date, upload_date, total_price, json_str, data_signature, image_hash),
        )
        new_id = c.lastrowid

        # ── Insert line_items ternormalisasi (konversi defensif) ──
        for item in new_items:
            qty_raw = item.get("item_qty")
            item_price = item["item_price"]
            item_discount = item["item_discount"]

            try:
                item_qty = int(float(qty_raw)) if qty_raw not in (None, "") else 1
            except (ValueError, TypeError):
                item_qty = 1

            c.execute(
                """INSERT INTO line_items
                   (receipt_id, name, category, item_qty, item_price, item_discount)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    new_id,
                    item.get("name", ""),
                    item.get("category", "Lainnya"),
                    item_qty,
                    item_price,
                    item_discount,
                ),
            )

        conn.commit()
        success, msg = True, "Berhasil disimpan."

    except sqlite3.IntegrityError:
        conn.rollback()
        success, msg = False, "Gagal menyimpan: Duplikat terdeteksi."
        new_id = None
    except Exception as e:
        # Jaga-jaga: exception lain → rollback agar transaksi tidak setengah jalan
        conn.rollback()
        success, msg = False, f"Gagal menyimpan: {e}"
        new_id = None
    finally:
        conn.close()

    return success, msg, new_id




def get_all_receipts():
    init_db()
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT id, receipt_date, upload_date, json_data FROM receipts ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return [
        {"id": r[0], "receipt_date": r[1], "upload_date": r[2], "data": json.loads(r[3])}
        for r in rows
    ]


def delete_receipt(receipt_id: int):
    init_db()
    conn = get_conn()
    c = conn.cursor()
    c.execute("DELETE FROM line_items WHERE receipt_id = ?", (receipt_id,))
    c.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
    conn.commit()
    conn.close()


init_db()