import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.database import get_all_receipts
from pipeline.vector_store import get_vector_store

def main():
    receipts = get_all_receipts()
    print(f"Rebuild vector index dari {len(receipts)} struk di SQLite...")
    store = get_vector_store()
    n = store.rebuild(receipts)
    print(f"✅ Selesai. {n} chunk ter-index.")
    print(f"   Index  : vector_store.index")
    print(f"   Meta   : vector_store_meta.json")

if __name__ == "__main__":
    main()