"""
Inspect: bagaimana 5 struk di SQLite diubah menjadi chunk vektor FAISS.
"""
import sys, os, json
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.database import get_all_receipts, DB_PATH
from pipeline.vector_store import get_vector_store, INDEX_PATH, META_PATH


def main():
    print("=" * 70)
    print("INSPECT CHUNKS — Receipts → Vector Store")
    print("=" * 70)

    receipts = get_all_receipts()
    print(f"\n📦 SQLite: {len(receipts)} struk di {DB_PATH.name}")

    store = get_vector_store()
    print(f"📊 FAISS : {len(store.meta)} vektor di {INDEX_PATH.name}")
    if store.index is not None:
        print(f"           Dimensi vektor : {store.index.d}")
        print(f"           Total vektor   : {store.index.ntotal}")
        print(f"           Metric         : Inner Product (cosine similarity)")
    print(f"📝 Meta  : {len(store.meta)} entri di {META_PATH.name}")

    print(f"\n🔧 Model Embedder: {store.model.__class__.__name__}")
    try:
        from pipeline.vector_store import EMBED_MODEL
        print(f"           Nama model : {EMBED_MODEL}")
    except Exception:
        pass

    # ── Proses tiap struk ──
    for i, r in enumerate(receipts, 1):
        receipt_id = r["id"]
        data = r["data"]
        header = data.get("header", {}) or {}
        items = data.get("line_items", []) or []

        print("\n" + "─" * 70)
        print(f"[{i}] receipt_id = {receipt_id}")
        print("─" * 70)

        # Data mentah
        print("\n📥 DATA MENTAH (dari JSON di SQLite):")
        print(f"   store_name   : {header.get('store_name')}")
        print(f"   receipt_date : {header.get('receipt_date')}")
        print(f"   total_price  : {header.get('total_price')}")
        print(f"   tax_price    : {header.get('tax_price')}")
        print(f"   subtotal     : {header.get('subtotal')}")
        print(f"   line_items   : {len(items)} item")
        for j, it in enumerate(items[:3], 1):  # tampilkan 3 pertama saja
            print(f"      {j}. {it.get('name')} | {it.get('category')} | qty={it.get('item_qty')} | Rp{it.get('item_price')}")
        if len(items) > 3:
            print(f"      ... ({len(items) - 3} item lainnya)")

        # Hasil chunk
        chunk_text = store._receipt_to_text(data)
        print("\n📝 CHUNK NARATIF (hasil _receipt_to_text):")
        print(f"   {chunk_text}")
        print(f"   Panjang: {len(chunk_text)} karakter")

        # Metadata di FAISS
        meta_match = next((m for m in store.meta if m.get("receipt_id") == receipt_id), None)
        if meta_match:
            print("\n🏷️  METADATA di vector_store_meta.json:")
            for k, v in meta_match.items():
                if k == "text":
                    print(f"   text : (sama dengan chunk di atas, {len(str(v))} char)")
                else:
                    print(f"   {k:<10} : {v}")

        # Vector (jika ada)
        if store.index is not None and meta_match:
            try:
                idx = store.meta.index(meta_match)
                vec = store.index.reconstruct(idx)
                print(f"\n🔢 VEKTOR FAISS (384 dimensi):")
                print(f"   Index posisi : {idx}")
                print(f"   Bentuk       : {vec.shape}")
                print(f"   Nilai        : [{', '.join(f'{x:.4f}' for x in vec[:8])}, ...]")
                print(f"   Norm         : {float((vec**2).sum()**0.5):.4f} (harusnya ~1.0 untuk normalized)")
            except Exception as e:
                print(f"   ⚠️  Tidak bisa reconstruct vektor: {e}")

    print("\n" + "=" * 70)
    print("✅ Selesai.")
    print("=" * 70)


if __name__ == "__main__":
    main()