from fastapi import Form
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, ImageOps
from typing import Literal
import io
import sys
import os
from pydantic import BaseModel
from api.database import save_receipt, get_all_receipts, delete_receipt
from pipeline.ultimate_ocr import extract_with_ultimate_ocr, _to_iso_date
from pipeline.vector_store import get_vector_store
from pipeline.llm_extraction import ask_history_rag_from_chunks
from pipeline.sql_rag import route_question, answer_with_sql


# Tambahkan path agar bisa import pipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.ocr_v2 import run_ocr
from pipeline.extraction import extract_entities_from_ocr
from pipeline.llm_extraction import ask_with_rag, ask_history_rag

app = FastAPI(title="Financial Document Intelligence API")

HF_REPO = "davidpsb/layoutlmv3-cord-financial"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def read_root():
    return {"message": "Welcome to Financial Document Intelligence API"}


@app.post("/extract")
async def extract_document(
    file: UploadFile = File(...),
    engine: Literal["layoutlm", "ultimate_ocr"] = Form("layoutlm"),
    use_preprocessing: bool = Form(True),
    use_regex: bool = Form(True),
    use_llm_gate: bool = Form(True),
    blur_size: int = Form(3),
    clip_limit: float = Form(2.0),
    thresh_method: str = Form("otsu"),
):
    """
    Endpoint ekstraksi struk.
    - engine = "layoutlm"     → pipeline utama (doctr + LayoutLMv3 + Regex/LLM Gate)
    - engine = "ultimate_ocr" → Ultimate OCR v2 (Local MLLM via llama.cpp + GGUF)

    Kedua engine mengembalikan skema yang sama:
        {
            "header": {"store_name", "receipt_date", "total_price", "tax_price", "subtotal"},
            "line_items": [{"name", "category", "item_qty", "item_price", "item_discount"}, ...],
            "engine": "layoutlm" | "ultimate_ocr_v2"
        }
    """
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar (JPG/PNG).")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran foto maksimal 20 MB per file.")

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Ukuran foto maksimal 20 MB per file.")
        try:
            with Image.open(io.BytesIO(contents)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Gambar tidak dapat dibaca.") from exc

        # ── ROUTING BERDASARKAN ENGINE ──
        if engine == "ultimate_ocr":
            extracted_data = extract_with_ultimate_ocr(image)
            if "error" in extracted_data:
                raise HTTPException(status_code=500, detail=extracted_data["error"])
            # engine field sudah disertakan oleh wrapper ("ultimate_ocr_v2")
        else:
            CONFIG = {
                "blur_size": blur_size,
                "use_clahe": True,
                "clip_limit": clip_limit,
                "thresh_method": thresh_method,
                "block_size": 11,
                "c_value": 2,
            }
            ocr_result = run_ocr(image, use_preprocessing=use_preprocessing, **CONFIG)
            extracted_data = extract_entities_from_ocr(
                ocr_result=ocr_result,
                image=image,
                ml_repo=HF_REPO,
                use_regex=use_regex,
                use_llm_gate=use_llm_gate,
            )
            extracted_data["engine"] = "layoutlm"

        # ── NORMALISASI TANGGAL KE ISO (YYYY-MM-DD) ──
        # Ultimate OCR wrapper sudah melakukan ini sendiri; layoutlm bisa menghasilkan
        # format tanggal berbeda dari LLM ("3 DEC '26", "07-12-2026", dsb).
        # Defensif: panggil ulang _to_iso_date — idempoten, ISO akan dikembalikan apa adanya.
        if isinstance(extracted_data, dict) and "header" in extracted_data:
            hdr = extracted_data.get("header")
            if isinstance(hdr, dict) and hdr.get("receipt_date"):
                hdr["receipt_date"] = _to_iso_date(hdr["receipt_date"])

        return {
            "filename": file.filename,
            "status": "success",
            "data": extracted_data,
        }

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan internal: {str(e)}")



# ==========================================
# SCHEMAS (Pydantic Models)
# ==========================================
class AskRequest(BaseModel):
    question: str
    extracted_data: dict

class SaveRequest(BaseModel):
    data: dict
    image_hash: str = None
    force_save: bool = False

class AskHistoryRequest(BaseModel):
    question: str

# ==========================================
# ENDPOINTS (Lanjutan)
# ==========================================

@app.post("/ask")
async def ask_question(request: AskRequest):
    try:
        answer = ask_with_rag(request.question, request.extracted_data)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/save")
async def save_to_db(request: SaveRequest):
    try:
        try:
            success, msg, new_id = save_receipt(request.data, request.image_hash, request.force_save)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not success:
            raise HTTPException(status_code=409, detail=msg)

        # Index ke vector store (True RAG)
        try:
            store = get_vector_store()
            store.add_receipt(new_id, request.data)
        except Exception as e:
            print(f"⚠️ Gagal menambah ke vector store: {e}")

        return {"status": "success", "message": msg, "receipt_id": new_id}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/ask_history")
async def ask_history(request: AskHistoryRequest):
    try:
        all_receipts = get_all_receipts()
        if not all_receipts:
            return {
                "answer": "Belum ada data struk di database. Silakan simpan struk terlebih dahulu.",
                "route": None,
                "sources": [],
            }

        # ── ROUTER DETERMINISTIK ──
        route = route_question(request.question)

        if route == "sql":
            sql_resp = answer_with_sql(request.question)
            # Jika SQL gagal → fallback ke vector (tanpa hentikan user)
            if sql_resp.get("intent") == "unknown" or sql_resp.get("data") is None:
                print(f"⚠️ SQL route tidak menghasilkan data, fallback ke vector.")
            else:
                return sql_resp

        # ── VECTOR RAG (existing) ──
        store = get_vector_store()
        if not store.meta:
            store.rebuild(all_receipts)
        hits = store.search(request.question, top_k=5)

        if hits:
            answer = ask_history_rag_from_chunks(request.question, hits)
            sources = [
                {"receipt_id": h["receipt_id"], "store": h["store"], "date": h["date"], "score": h["score"]}
                for h in hits
            ]
            return {"answer": answer, "route": "vector", "sources": sources}

        # ── Fallback: context stuffing lama ──
        receipts_data_only = [r["data"] for r in all_receipts]
        answer = ask_history_rag(request.question, receipts_data_only)
        return {"answer": answer, "route": "vector-fallback", "sources": []}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))







@app.get("/receipts")
async def get_receipts():
    try:
        receipts = get_all_receipts()
        return {"status": "success", "data": receipts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@app.delete("/receipts/{receipt_id}")
async def delete_receipt_endpoint(receipt_id: int):
    try:
        delete_receipt(receipt_id)
        # Rebuild index supaya chunk terhapus juga
        try:
            store = get_vector_store()
            store.rebuild(get_all_receipts())
        except Exception as e:
            print(f"⚠️ Gagal rebuild vector store setelah delete: {e}")
        return {"status": "success", "message": f"Receipt {receipt_id} deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
