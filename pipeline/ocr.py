from dataclasses import dataclass
from typing import List
import numpy as np
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

@dataclass
class OCRWord:
    text: str
    bbox: List[List[int]] # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float

@dataclass
class OCRResult:
    words: List[OCRWord]

# Inisialisasi model doctr secara global
_doctr_model = None

def run_ocr(image) -> OCRResult:
    """Fungsi utama untuk membaca teks dari gambar menggunakan doctr."""
    global _doctr_model
    
    if _doctr_model is None:
        print("Menginisialisasi doctr OCR (hanya sekali)...")
        _doctr_model = ocr_predictor(pretrained=True)
    
    # doctr membutuhkan input numpy array (RGB)
    img_array = np.array(image)
    
    # Jalankan OCR
    result = _doctr_model([img_array])
    
    words = []
    # Ambil dimensi gambar
    height, width, _ = img_array.shape
    
    # Ekstrak hasil (doctr mengembalikan struktur nested: pages -> blocks -> lines -> words)
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    text = word.value
                    if not text.strip():
                        continue
                        
                    # doctr mengembalikan koordinat relatif (0.0 - 1.0), kita ubah ke skala piksel
                    (x_min, y_min), (x_max, y_max) = word.geometry
                    
                    x0 = int(x_min * width)
                    y0 = int(y_min * height)
                    x1 = int(x_max * width)
                    y1 = int(y_max * height)
                    
                    bbox = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    
                    words.append(OCRWord(
                        text=text,
                        bbox=bbox,
                        confidence=float(word.confidence)
                    ))
                    
    return OCRResult(words=words)