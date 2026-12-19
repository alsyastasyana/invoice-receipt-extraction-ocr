"""
Script sekali jalan: normalisasi receipt_date di DB (kolom & JSON header)
agar semuanya ISO YYYY-MM-DD.

Jalankan setelah patch DB_PATH di api/database.py (mengarah ke data/runtime/).
"""
import sqlite3
import json
import sys
import os
import shutil
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.database import normalize_date_iso, DB_PATH


def _backup_db(db_path: Path) -> Path:
    """Buat backup dengan timestamp sebelum migrasi."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = db_path.with_suffix(db_path.suffix + f".bak_{stamp}")
    shutil.copy2(db_path, backup)
    return backup


def _looks_like_date(s) -> bool:
    """Heuristik kasar: minimal 4 digit angka = kandidat tanggal valid."""
    if s is None:
        return False
    return sum(c.isdigit() for c in str(s)) >= 4


def main():
    db_path = Path(DB_PATH)

    # ── Validasi file DB ──
    if not db_path.exists():
        print(f"❌ Database tidak ditemukan: {db_path}")
        print("   Pastikan DB_PATH di api/database.py sudah benar.")
        print("   (Jika DB sudah dipindah ke data/runtime/, update DB_PATH dulu.)")
        return

    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()

    # ── Validasi tabel receipts ada (mencegah salah file) ──
    try:
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='receipts'")
        if not c.fetchone():
            print(f"❌ Tabel 'receipts' tidak ada di {db_path}")
            print("   Kemungkinan file DB salah atau kosong. Migrasi dibatalkan.")
            conn.close()
            return
    except sqlite3.Error as e:
        print(f"❌ Error membaca database: {e}")
        conn.close()
        return

    # ── Backup otomatis ──
    try:
        backup_path = _backup_db(db_path)
        print(f"📦 Backup dibuat: {backup_path.name}\n")
    except Exception as e:
        print(f"⚠️  Gagal membuat backup: {e}")
        ans = input("Lanjut tanpa backup? (y/N): ").strip().lower()
        if ans != "y":
            conn.close()
            print("Dibatalkan.")
            return

    # ── Migrasi ──
    c.execute("SELECT id, receipt_date, json_data FROM receipts")
    rows = c.fetchall()
    total = len(rows)

    print(f"🔍 Memeriksa {total} baris...\n")

    fixed = 0
    unchanged = 0
    skipped = 0

    for rid, rdate, json_str in rows:
        new_date = normalize_date_iso(rdate)

        # Safety: jangan timpa data lama yang tampak punya angka jika
        # normalizer gagal (kembali "Unknown").
        if new_date == "Unknown" and _looks_like_date(rdate):
            print(f"  ⚠️  id={rid}: '{rdate}' tidak dapat dinormalisasi — DI-SKIP")
            skipped += 1
            continue

        # Sinkronkan header.receipt_date di json_data
        try:
            data = json.loads(json_str)
        except Exception:
            data = None

        new_json = json_str
        if data is not None:
            hdr = data.setdefault("header", {})
            if hdr.get("receipt_date") != new_date:
                hdr["receipt_date"] = new_date
                new_json = json.dumps(data, sort_keys=True)

        if new_date != rdate or new_json != json_str:
            c.execute(
                "UPDATE receipts SET receipt_date = ?, json_data = ? WHERE id = ?",
                (new_date, new_json, rid),
            )
            fixed += 1
            print(f"  ✓ id={rid}: '{rdate}' → '{new_date}'")
        else:
            unchanged += 1

    conn.commit()
    conn.close()

    print(f"\n{'='*60}")
    print("✅ Migrasi selesai.")
    print(f"   Total baris     : {total}")
    print(f"   Diperbaiki      : {fixed}")
    print(f"   Tidak berubah   : {unchanged}")
    print(f"   Di-skip         : {skipped}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()