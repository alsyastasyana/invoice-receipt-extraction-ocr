"""
LLM extraction module for Indonesian receipts.
"""
import os
import json
import re
from pathlib import Path
import json_repair

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# ==========================================
# [FIX 1] Load .env dari root project
# ==========================================
_dotenv_path = Path(__file__).resolve().parent.parent / ".env"
if _dotenv_path.exists():
    load_dotenv(dotenv_path=_dotenv_path)
else:
    load_dotenv()

# ==========================================
# [FIX 2] Gunakan Model yang Lebih Cerdas
# ==========================================
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ==========================================
# FUNGSI PEMBERSIH (POST-PROCESSING)
# ==========================================
def clean_number(value):
    if value is None: return 0
    raw = str(value).strip()
    if not raw or raw.lower() in ['sub', 'none', 'null', '-']: return 0
    if not any(c.isdigit() for c in raw): return 0

    s = raw.replace("I", "1").replace("l", "1").replace("O", "0")
    s = re.sub(r'(?<=\d)\s+(?=\d)', '', s)
    s = re.sub(r'[^\d\.,\-]', '', s)
    if not s: return 0

    if "." in s and "," in s:
        if s.rfind(".") < s.rfind(","):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            s = s.replace(".", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")

    try:
        n = float(s)
        return int(n) if n == int(n) else n
    except ValueError:
        return 0

def clean_item_name(name):
    if not name: return "Unknown Item"
    replacements = {'ç': 'c', 'r/M': 'F/M', '8B': 'E&B', 'ILM': 'IDM'}
    for old, new in replacements.items():
        name = name.replace(old, new)
    return re.sub(r'\s+', ' ', name).strip()

# ==========================================
# FUNGSI UTAMA LLM
# ==========================================
def extract_with_llm(ocr_text: str) -> dict:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY tidak ditemukan di .env"}

    # Menambahkan max_tokens agar tidak truncation (terpotong)
    llm = ChatGroq(
        api_key=api_key, 
        model_name=MODEL_NAME, 
        temperature=0, 
        max_tokens=4096 
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Anda adalah sistem AI ahli ekstraksi data struk restoran. "
                   "Tugas Anda adalah menggabungkan nama makanan yang terpotong menjadi satu baris utuh."),
        ("user", """Ekstrak data dari teks OCR berikut ke dalam format JSON:
        {{
          "store_name": "string (Nama toko)",
          "receipt_date": "string (Tanggal transaksi struk dengan format YYYY-MM-DD. Jika tidak ada, isi 'Unknown')",
          "total_price": "number (Cari 'TOTAL' atau 'GRAND TOTAL')",
          "tax_price": "number (Cari 'PPN', 'TAX', atau 'Pb1')",
          "subtotal": "number (Cari 'Sub Total', 'Items', atau 'DPP')",
          "line_items": [
            {{
              "name": "string (Nama LENGKAP makanan)",
              "category": "string (Makanan/Minuman/Lainnya)",
              "item_qty": "number",
              "item_price": "number",
              "item_discount": "number (isi 0 jika tidak ada)"
            }}
          ]
        }}

        ATURAN PENGGABUNGAN (SANGAT PENTING!):
        Teks OCR membuang enter (baris baru). Jadi, kamu harus membaca polanya.
        Jika ada teks yang TIDAK memiliki Qty dan Harga, itu adalah lanjutan nama makanan sebelumnya.
        
        Contoh dari teks OCR:
        "Smoked Chicken Fried 1 43,637 Rice Nasi Goreng Bebek 1 45,455 Cabe Ijo Nasi + Udang Goreng 1 49,091 Tepung"
        
        Cara mengekstraknya:
        1. "Smoked Chicken Fried" punya qty 1 harga 43,637. Kata "Rice" tidak punya harga, gabungkan: "Smoked Chicken Fried Rice".
        2. "Nasi Goreng Bebek" punya qty 1 harga 45,455. Kata "Cabe Ijo" tidak punya harga, gabungkan: "Nasi Goreng Bebek Cabe Ijo".
        3. "Nasi + Udang Goreng" punya qty 1 harga 49,091. Kata "Tepung" tidak punya harga, gabungkan: "Nasi + Udang Goreng Tepung".

        ATURAN LAIN:
        - Pb1 10% adalah pajak (tax_price).
        - ABAIKAN teks sampah seperti "Date:", "Receipt No:", "Dine In", "Cashier", "Before Rounding".
        - JANGAN berhitung matematika. Ambil angka asli.
        - Wajib format JSON valid.

        Teks OCR:
        {ocr_text}
        """)
    ])

    chain = prompt | llm

    try:
        response = chain.invoke({"ocr_text": ocr_text})
        clean_json = response.content.strip().replace("```json", "").replace("```", "").strip()

        start_idx = clean_json.find('{')
        end_idx = clean_json.rfind('}')
        if start_idx != -1 and end_idx != -1:
            clean_json = clean_json[start_idx:end_idx + 1]

        try:
            raw_data = json.loads(clean_json)
        except json.JSONDecodeError:
            print("⚠️ JSON rusak, memperbaiki dengan json_repair...")
            raw_data = json_repair.loads(clean_json)

        cleaned_items = []
        for item in raw_data.get("line_items", []):
            qty_val = clean_number(item.get("item_qty", 1))
            price_val = clean_number(item.get("item_price", 0))
            discount_val = clean_number(item.get("item_discount", 0))

            cleaned_items.append({
                "name": clean_item_name(item.get("name", "")),
                "category": item.get("category", "Lainnya"),
                "item_qty": int(qty_val) if qty_val > 0 else 1,
                "item_price": price_val,
                "item_discount": -abs(discount_val) if discount_val != 0 else 0,
            })

        return {
            "store_name": raw_data.get("store_name", "Unknown Store"),
            "receipt_date": raw_data.get("receipt_date", "Unknown"), # <--- Tambahan Tanggal
            "total_price": clean_number(raw_data.get("total_price", 0)),
            "tax_price": clean_number(raw_data.get("tax_price", 0)),
            "subtotal": clean_number(raw_data.get("subtotal", 0)),
            "line_items": cleaned_items,
        }

    except Exception as e:
        return {"error": f"Gagal memproses LLM: {str(e)}"}

# ==========================================
# RAG & HELPER
# ==========================================
def ask_about_extracted(question: str, extracted_data: dict) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key: return "API Key Groq tidak ditemukan."

    llm = ChatGroq(
        api_key=api_key, 
        model_name=MODEL_NAME, 
        temperature=0.1, 
        max_tokens=4096
    )
    context = json.dumps(extracted_data, indent=2)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Jawablah pertanyaan user HANYA berdasarkan data struk JSON yang diberikan. Jika tidak ada, katakan 'Maaf, data tidak ditemukan'."),
        ("user", "Data Struk:\n{context}\n\nPertanyaan: {question}")
    ])

    chain = prompt | llm
    try:
        return chain.invoke({"context": context, "question": question}).content
    except Exception as e:
        return f"Error: {str(e)}"

ask_with_rag = ask_about_extracted

def print_extraction_result(title, result):
    print(f"\n{'─' * 60}\n📋 {title}\n{'─' * 60}")
    if not isinstance(result, dict) or "error" in result:
        print(f"  ❌ ERROR: {result.get('error') if isinstance(result, dict) else result}")
        return

    if "header" in result:
        header = result.get("header", {}) or {}
        items = result.get("line_items", []) or []
        print("  HEADER:")
        for k, v in header.items():
            print(f"    {k:<18}: {v if v is not None else '—'}")
    else:
        items = result.get("line_items", []) or []
        print("  HEADER:")
        for k in ["store_name", "receipt_date", "total_price", "tax_price", "subtotal"]:
            if k in result: print(f"    {k:<18}: {result[k]}")

    print(f"\n  LINE ITEMS ({len(items)} item):")
    for i, item in enumerate(items, 1):
        name = item.get("name", "?")
        price = item.get("item_price", "—")
        qty = item.get("item_qty", "")
        print(f"    {i}. {name:<35} ×{qty}  {price}")
    print('─' * 60)

def ask_history_rag(question: str, all_receipts: list) -> str:
    """Menjawab pertanyaan berdasarkan riwayat semua struk yang tersimpan."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key: return "API Key Groq tidak ditemukan."

    llm = ChatGroq(
        api_key=api_key, 
        model_name=MODEL_NAME, 
        temperature=0, 
        max_tokens=4096
    )
    
    context = json.dumps(all_receipts, indent=2)
    context = context[:15000] 

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Anda adalah asisten keuangan pribadi. Jawablah pertanyaan user berdasarkan DATA RIWAYAT STRUK yang diberikan. "
                   "Lakukan perhitungan matematika (penjumlahan/filter) jika user memintanya. "
                   "Jawab dengan ramah dan format mata uang Rupiah (Rp)."),
        ("user", "Data Riwayat Struk:\n{context}\n\nPertanyaan: {question}")
    ])

    chain = prompt | llm
    try:
        return chain.invoke({"context": context, "question": question}).content
    except Exception as e:
        return f"Error: {str(e)}"
    

def ask_history_rag_from_chunks(question: str, chunks: list) -> str:
    """Menjawab pertanyaan berdasarkan chunk hasil retrieval (True RAG)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "API Key Groq tidak ditemukan."

    llm = ChatGroq(api_key=api_key, model_name=MODEL_NAME, temperature=0, max_tokens=4096)

    context_lines = []
    for i, c in enumerate(chunks, 1):
        context_lines.append(
            f"[Sumber {i}] (toko: {c.get('store')}, tanggal: {c.get('date')}, id: {c.get('receipt_id')})\n"
            f"{c.get('text')}"
        )
    context = "\n\n".join(context_lines)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Anda adalah asisten keuangan pribadi. Jawablah pertanyaan user HANYA berdasarkan potongan data struk yang diberikan. "
         "Jika perlu, sebutkan nomor sumber yang kamu pakai. Lakukan perhitungan jika user memintanya. "
         "Format nominal uang dalam Rupiah (Rp). Jika data tidak cukup, katakan 'Data tidak ditemukan di riwayat.'"),
        ("user", "Data Riwayat Struk (relevan):\n{context}\n\nPertanyaan: {question}")
    ])

    chain = prompt | llm
    try:
        return chain.invoke({"context": context, "question": question}).content
    except Exception as e:
        return f"Error: {str(e)}"