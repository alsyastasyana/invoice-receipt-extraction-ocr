import os
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from peft import PeftModel
from dotenv import load_dotenv

# 1. Load Token dari .env
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# 2. Konfigurasi Path
HF_REPO = "davidpsb/layoutlmv3-cord-financial" 
LOCAL_DIR = "layoutlmv3-cord-lora"       # <--- PERBAIKAN: Hapus "../"
BASE_MODEL = "microsoft/layoutlmv3-base"

def main():
    if not HF_TOKEN:
        print("❌ Error: HF_TOKEN tidak ditemukan di file .env")
        return

    print("1. Memuat processor dari folder lokal...")
    # Jika masih error di sini, kita bisa langsung pakai base processor
    processor = LayoutLMv3Processor.from_pretrained(BASE_MODEL, apply_ocr=False)
    
    print(f"2. Mengunggah processor ke {HF_REPO}...")
    processor.push_to_hub(HF_REPO, token=HF_TOKEN)

    print("3. Memuat Base Model...")
    base_model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=31 
    )
    
    print("4. Menggabungkan LoRA Adapter ke Base Model...")
    model = PeftModel.from_pretrained(base_model, LOCAL_DIR)
    model = model.merge_and_unload() 
    
    print(f"5. Mengunggah model ke {HF_REPO} (Proses ini butuh waktu)...")
    model.push_to_hub(HF_REPO, token=HF_TOKEN)
    
    print(f"\n✅ SUKSES! Semua file (Processor & Model) tersedia di:")
    print(f"🔗 https://huggingface.co/{HF_REPO}")

if __name__ == "__main__":
    main()