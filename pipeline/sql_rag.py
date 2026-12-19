"""
Hybrid SQL RAG untuk riwayat struk.

Prinsip:
  - Router deterministik berbasis kata kunci (bukan LLM) → stabil.
  - Template SQL (ditulis tetap) → tidak bergantung pada halusinasi SQL.
  - LLM hanya dipakai untuk MENYUSUN kalimat jawaban dari hasil yang sudah benar.
"""
import os
import re
import sqlite3
import json
from pathlib import Path

_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "runtime" / "receipts.db"

# ==========================================
# KONSTANTA
# ==========================================
MONTHS = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

CATEGORIES = {
    "makanan": "Makanan",
    "minuman": "Minuman",
    "kebutuhan rumah": "Kebutuhan Rumah",
    "perawatan diri": "Perawatan Diri",
    "lainnya": "Lainnya",
}

# Keyword router
SQL_KEYWORDS = [
    "berapa total", "total", "jumlah", "sum", "hitung", "pengeluaran",
    "bulan", "tanggal", "antar", "sejak", "sampai", "tahun",
    "terbesar", "terkecil", "tertinggi", "terendah", "termahal", "paling mahal",
    "paling banyak", "paling sering", "rata-rata", "average",
    "kategori", "per kategori", "tiap kategori",
    "toko", "vendor", "merchant",
    "kapan", "terakhir", "pertama",
    "berapa kali", "count", "frekuensi",
    "bandingkan", "vs", "lebih besar", "lebih kecil",
]

VECTOR_KEYWORDS = [
    "apa saja", "jelaskan", "ceritakan", "deskripsikan",
    "seperti apa", "mirip", "rekomendasi", "saran",
    "mengapa", "kenapa", "bagaimana", "bagaimana kalau",
]


# ==========================================
# ROUTER
# ==========================================
def route_question(question: str) -> str:
    """Return 'sql' atau 'vector'."""
    q = question.lower()
    sql_score = sum(1 for k in SQL_KEYWORDS if k in q)
    vec_score = sum(1 for k in VECTOR_KEYWORDS if k in q)
    if sql_score > 0 and sql_score >= vec_score:
        return "sql"
    return "vector"


# ==========================================
# EKSTRAKSI PARAMETER
# ==========================================
def _extract_month(q: str):
    """Extract 'YYYY-MM' dari pertanyaan, atau None."""
    q = q.lower()
    for m, num in MONTHS.items():
        if m in q:
            year_match = re.search(r"\b(20\d{2})\b", q)
            year = year_match.group(1) if year_match else "2026"
            return f"{year}-{num:02d}"
    return None


def _extract_category(q: str):
    """Extract kategori yang disebutkan, atau None."""
    q = q.lower()
    for key, val in CATEGORIES.items():
        if key in q:
            return val
    return None


def _extract_item_name(q: str):
    """Extract nama item setelah kata 'beli/membeli/belanja'."""
    q = q.lower()
    m = re.search(r"(?:beli|membeli|belanja|membeli)\s+([a-z0-9][a-z0-9\s]{1,40}?)(?:\?|$|di\b|pada\b|bulan\b)", q)
    if m:
        return m.group(1).strip()
    return None


# ==========================================
# INTENT DETECTION
# ==========================================
def _detect_intent(question: str) -> str:
    q = question.lower()

    if "kapan" in q or ("terakhir" in q and ("beli" in q or "belanja" in q)):
        return "last_purchase"
    if "berapa kali" in q or "frekuensi" in q or "count" in q:
        return "count_item"
    if any(k in q for k in ["terbesar", "tertinggi", "termahal", "paling mahal", "paling tinggi"]) and any(
        k in q for k in ["item", "barang", "produk", "belanjaan"]
    ):
        return "top_items"
    if any(k in q for k in ["toko", "merchant", "vendor"]) and any(
        k in q for k in ["sering", "banyak", "top", "paling", "terbesar"]
    ):
        return "top_stores"
    if "kategori" in q and not _extract_category(q):
        return "total_per_category"

    cat = _extract_category(q)
    has_total_kw = any(k in q for k in ["total", "berapa", "pengeluaran", "belanja", "jumlah", "hitung"])
    if cat and has_total_kw:
        month = _extract_month(q)
        return "total_category_month" if month else "total_category"

    month = _extract_month(q)
    if month and has_total_kw:
        return "total_month"

    if has_total_kw:
        return "total_all"

    return "unknown"


# ==========================================
# EXECUTE SQL
# ==========================================
def execute_sql_intent(intent: str, question: str):
    """
    Return (result_dict, raw_answer_str, sql_used_str).
    result_dict = data yang dikirim ke LLM.
    """
    q = question.lower()
    conn = sqlite3.connect(str(_DB_PATH))
    c = conn.cursor()

    try:
        if intent == "total_all":
            c.execute("SELECT COUNT(*), COALESCE(SUM(total_price), 0) FROM receipts")
            n, total = c.fetchone()
            if n == 0:
                return None, "Belum ada data struk.", None
            sql = "SELECT COUNT(*), SUM(total_price) FROM receipts"
            return (
                {"n_receipts": n, "total_price": total},
                f"Anda memiliki {n} struk dengan total pengeluaran Rp{total:,.0f}.",
                sql,
            )

            
        if intent == "total_month":
            month = _extract_month(q)  # '2026-12'
            month_compact = month.replace("-", "")  # '202612'
            c.execute(
                """SELECT COUNT(*), COALESCE(SUM(total_price), 0)
                   FROM receipts
                   WHERE receipt_date LIKE ? OR REPLACE(receipt_date, '-', '') LIKE ?""",
                (f"{month}%", f"{month_compact}%"),
            )
            n, total = c.fetchone()
            
            
            if n == 0:
                return None, f"Tidak ada data struk untuk bulan {month}.", None
            sql = f"SELECT COUNT(*), SUM(total_price) FROM receipts WHERE receipt_date LIKE '{month}%'"
            return (
                {"month": month, "n_receipts": n, "total_price": total},
                f"Bulan {month}: {n} struk, total Rp{total:,.0f}.",
                sql,
            )

        if intent == "total_category":
            cat = _extract_category(q)
            c.execute(
                """SELECT COUNT(*), COALESCE(SUM(l.item_price * l.item_qty - l.item_discount), 0)
                   FROM line_items l JOIN receipts r ON r.id = l.receipt_id
                   WHERE LOWER(l.category) = LOWER(?)""",
                (cat,),
            )
            
            n, total = c.fetchone()
            if n == 0:
                return None, f"Tidak ada data untuk kategori {cat}.", None
            sql = f"SELECT COUNT(*), SUM(item_price*item_qty - item_discount) FROM line_items WHERE category='{cat}'"
            return (
                {"category": cat, "n_items": n, "total_price": total},
                f"Kategori {cat}: {n} item, total Rp{total:,.0f}.",
                sql,
            )

        if intent == "total_category_month":
            cat = _extract_category(q)
            month = _extract_month(q)
            c.execute(
                """SELECT COUNT(*), COALESCE(SUM(l.item_price * l.item_qty - l.item_discount), 0)
                   FROM line_items l JOIN receipts r ON r.id = l.receipt_id
                   WHERE LOWER(l.category) = LOWER(?) AND r.receipt_date LIKE ?""",
                (cat, f"{month}%"),
            )
            n, total = c.fetchone()
            if n == 0:
                return None, f"Tidak ada data untuk kategori {cat} pada bulan {month}.", None
            sql = f"SELECT ... FROM line_items JOIN receipts ... WHERE category='{cat}' AND month='{month}'"
            return (
                {"category": cat, "month": month, "n_items": n, "total_price": total},
                f"Kategori {cat} bulan {month}: {n} item, total Rp{total:,.0f}.",
                sql,
            )

        if intent == "total_per_category":
            c.execute(
                """SELECT category, COUNT(*), COALESCE(SUM(item_price * item_qty - item_discount), 0)
                   FROM line_items GROUP BY category ORDER BY 3 DESC"""
            )
            rows = c.fetchall()
            if not rows:
                return None, "Belum ada data line_items.", None
            data = [{"category": r[0], "n_items": r[1], "total_price": r[2]} for r in rows]
            summary = "; ".join(f"{d['category']}: Rp{d['total_price']:,.0f}" for d in data)
            sql = "SELECT category, COUNT(*), SUM(...) FROM line_items GROUP BY category"
            return (
                {"breakdown": data},
                f"Total pengeluaran per kategori: {summary}.",
                sql,
            )

        if intent == "top_stores":
            c.execute(
                """SELECT store_name, COUNT(*) AS n, COALESCE(SUM(total_price), 0) AS total
                   FROM receipts GROUP BY store_name ORDER BY n DESC LIMIT 5"""
            )
            rows = c.fetchall()
            if not rows:
                return None, "Belum ada data struk.", None
            data = [{"store_name": r[0], "n_visits": r[1], "total_price": r[2]} for r in rows]
            sql = "SELECT store_name, COUNT(*), SUM(total_price) FROM receipts GROUP BY store_name ORDER BY 2 DESC LIMIT 5"
            return (
                {"top_stores": data},
                "Toko paling sering dikunjungi: " + ", ".join(
                    f"{d['store_name']} ({d['n_visits']}x, Rp{d['total_price']:,.0f})" for d in data
                ) + ".",
                sql,
            )

        if intent == "top_items":
            c.execute(
                """SELECT name, MAX(item_price) AS max_price, COUNT(*) AS n
                   FROM line_items GROUP BY name ORDER BY max_price DESC LIMIT 5"""
            )
            rows = c.fetchall()
            if not rows:
                return None, "Belum ada data item.", None
            data = [{"name": r[0], "max_price": r[1], "n": r[2]} for r in rows]
            sql = "SELECT name, MAX(item_price), COUNT(*) FROM line_items GROUP BY name ORDER BY 2 DESC LIMIT 5"
            return (
                {"top_items": data},
                "Item paling mahal: " + ", ".join(
                    f"{d['name']} (Rp{d['max_price']:,.0f})" for d in data
                ) + ".",
                sql,
            )

        if intent == "last_purchase":
            item_name = _extract_item_name(q)
            if not item_name:
                return None, "Mohon sebutkan nama item (mis. 'kapan terakhir beli kopi?').", None
            c.execute(
                """SELECT r.receipt_date, r.store_name, l.name, l.item_price
                   FROM line_items l JOIN receipts r ON r.id = l.receipt_id
                   WHERE LOWER(l.name) LIKE LOWER(?)
                   ORDER BY r.receipt_date DESC LIMIT 1""",
                (f"%{item_name}%",),
            )
            row = c.fetchone()
            if not row:
                return None, f"Tidak ditemukan pembelian '{item_name}' di riwayat.", None
            sql = f"SELECT ... FROM line_items JOIN receipts ... WHERE name LIKE '%{item_name}%' ORDER BY date DESC LIMIT 1"
            return (
                {"receipt_date": row[0], "store": row[1], "item_name": row[2], "price": row[3]},
                f"Terakhir membeli '{row[2]}' pada {row[0]} di {row[1]} (Rp{row[3]:,.0f}).",
                sql,
            )

        if intent == "count_item":
            item_name = _extract_item_name(q)
            if not item_name:
                return None, "Mohon sebutkan nama item.", None
            c.execute(
                """SELECT COUNT(*), COALESCE(SUM(item_qty), 0), COALESCE(SUM(item_price * item_qty), 0)
                   FROM line_items WHERE LOWER(name) LIKE LOWER(?)""",
                (f"%{item_name}%",),
            )
            n, qty, total = c.fetchone()
            if n == 0:
                return None, f"Tidak ditemukan item '{item_name}'.", None
            sql = f"SELECT COUNT(*), SUM(item_qty), SUM(item_price*item_qty) FROM line_items WHERE name LIKE '%{item_name}%'"
            return (
                {"item_name": item_name, "n_transactions": n, "total_qty": qty, "total_spent": total},
                f"Item '{item_name}': dibeli {n} kali (total {qty} unit, Rp{total:,.0f}).",
                sql,
            )

        return None, "Maaf, pertanyaan tidak dapat dipetakan ke query yang diketahui.", None
    finally:
        conn.close()


# ==========================================
# LLM FORMATTING (narasi saja, no arithmetic)
# ==========================================
def format_answer_with_llm(question: str, sql_result: dict, raw_answer: str) -> str:
    """LLM hanya menyusun kalimat jawaban. Angka berasal dari SQL (sudah pasti)."""
    try:
        from pipeline.llm_extraction import ChatGroq, ChatPromptTemplate, MODEL_NAME
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return raw_answer
        llm = ChatGroq(api_key=api_key, model_name=MODEL_NAME, temperature=0, max_tokens=512)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Anda asisten keuangan. Jawab pertanyaan user HANYA berdasarkan hasil SQL berikut. "
             "JANGAN mengarang angka baru, JANGAN melakukan perhitungan ulang. "
             "Gunakan angka persis dari hasil. Format nominal Rupiah (Rp). Jawab singkat dan jelas."),
            ("user", "Pertanyaan: {q}\n\nHasil SQL (sudah final):\n{data}\n\nSusun jawaban singkat."),
        ])
        chain = prompt | llm
        return chain.invoke({"q": question, "data": json.dumps(sql_result, ensure_ascii=False, indent=2)}).content
    except Exception:
        return raw_answer


def answer_with_sql(question: str) -> dict:
    """
    Entry point untuk SQL RAG. Return dict siap kirim ke UI:
        {"answer", "route": "sql", "intent", "sql_used", "data", "sources": []}
    """
    intent = _detect_intent(question)
    if intent == "unknown":
        return {
            "answer": "Maaf, pertanyaan belum bisa dipetakan ke query SQL yang dikenal.",
            "route": "sql",
            "intent": "unknown",
            "sql_used": None,
            "data": None,
            "sources": [],
        }
    result, raw_answer, sql_used = execute_sql_intent(intent, question)
    if result is None:
        return {
            "answer": raw_answer,
            "route": "sql",
            "intent": intent,
            "sql_used": sql_used,
            "data": None,
            "sources": [],
        }
    final_answer = format_answer_with_llm(question, result, raw_answer)
    return {
        "answer": final_answer,
        "route": "sql",
        "intent": intent,
        "sql_used": sql_used,
        "data": result,
        "sources": [],
    }