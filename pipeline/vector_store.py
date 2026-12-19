"""
True RAG vector store: 1 struk = 1 chunk, embedding multilingual,
FAISS IndexFlatIP (cosine), persisten di disk (vector_store.index + meta.json).
"""
import os
import json
import threading
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
_ROOT = Path(__file__).resolve().parent.parent
_RUNTIME_DIR = _ROOT / "data" / "runtime"
_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
INDEX_PATH = _RUNTIME_DIR / "vector_store.index"
META_PATH = _RUNTIME_DIR / "vector_store_meta.json"


class ReceiptVectorStore:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = SentenceTransformer(EMBED_MODEL)
        self.index = None
        self.meta = []
        self._load()

    def _load(self):
        if INDEX_PATH.exists() and META_PATH.exists():
            try:
                self.index = faiss.read_index(str(INDEX_PATH))
                self.meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"⚠️ Gagal load vector index: {e}")
                self.index = None
                self.meta = []

    def _save(self):
        if self.index is not None:
            faiss.write_index(self.index, str(INDEX_PATH))
        META_PATH.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _receipt_to_text(self, receipt: dict) -> str:
        h = receipt.get("header", {}) or {}
        parts = [f"Struk dari {h.get('store_name', 'toko tidak diketahui')}"]
        if h.get("receipt_date"):
            parts.append(f"tanggal {h.get('receipt_date')}")
        items = receipt.get("line_items", []) or []
        if items:
            item_strs = []
            for i in items:
                disc = float(i.get("item_discount") or 0)
                s = (f"{i.get('name','?')} ({i.get('category','Lainnya')}) "
                     f"qty {i.get('item_qty',1)} harga Rp{i.get('item_price',0)}")
                if disc:
                    s += f" diskon Rp{abs(disc)}"
                item_strs.append(s)
            parts.append("item: " + "; ".join(item_strs))
        if h.get("subtotal"):
            parts.append(f"subtotal Rp{h.get('subtotal')}")
        if h.get("tax_price"):
            parts.append(f"pajak Rp{h.get('tax_price')}")
        if h.get("total_price"):
            parts.append(f"total Rp{h.get('total_price')}")
        return ". ".join(parts) + "."

    def add_receipt(self, receipt_id: int, receipt: dict):
        text = self._receipt_to_text(receipt)
        vec = self.model.encode([text], normalize_embeddings=True).astype("float32")
        with self._lock:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vec.shape[1])
            self.index.add(vec)
            h = receipt.get("header", {}) or {}
            self.meta.append({
                "receipt_id": receipt_id,
                "text": text,
                "store": h.get("store_name"),
                "date": h.get("receipt_date"),
                "total": h.get("total_price"),
            })
            self._save()
        return text

    def rebuild(self, receipts: list):
        """receipts = hasil get_all_receipts(): [{'id', 'data', ...}, ...]"""
        with self._lock:
            self.index = None
            self.meta = []
            if not receipts:
                self._save()
                return 0

            texts, new_meta = [], []
            for r in receipts:
                rid = r.get("id")
                data = r.get("data", {}) or {}
                text = self._receipt_to_text(data)
                h = data.get("header", {}) or {}
                texts.append(text)
                new_meta.append({
                    "receipt_id": rid,
                    "text": text,
                    "store": h.get("store_name"),
                    "date": h.get("receipt_date"),
                    "total": h.get("total_price"),
                })
            vecs = self.model.encode(texts, normalize_embeddings=True).astype("float32")
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            self.meta = new_meta
            self._save()
            return len(texts)

    def search(self, question: str, top_k: int = 5):
        if self.index is None or not self.meta:
            return []
        q_vec = self.model.encode([question], normalize_embeddings=True).astype("float32")
        k = min(top_k, len(self.meta))
        scores, ids = self.index.search(q_vec, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            m = dict(self.meta[idx])
            m["score"] = round(float(score), 4)
            results.append(m)
        return results


_singleton = None

def get_vector_store() -> ReceiptVectorStore:
    global _singleton
    if _singleton is None:
        _singleton = ReceiptVectorStore()
    return _singleton