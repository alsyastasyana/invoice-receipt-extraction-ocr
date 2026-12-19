from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from PIL import Image
import torch

# 1. Panggil model langsung dari Hugging Face!
HF_REPO = "davidpsb/layoutlmv3-cord-financial"
print("Memuat model dari Hugging Face...")
processor = LayoutLMv3Processor.from_pretrained(HF_REPO, apply_ocr=False)
model = LayoutLMv3ForTokenClassification.from_pretrained(HF_REPO)
model.eval()

print("✅ Model berhasil dimuat dari Hugging Face!")
print("Model siap digunakan untuk inferensi.")