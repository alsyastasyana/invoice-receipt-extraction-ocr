from dataclasses import dataclass
from typing import List
import cv2
import numpy as np
from PIL import Image, ImageOps  # <--- Tambahkan ImageOps
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

@dataclass
class OCRWord:
    text: str
    bbox: List[List[int]]
    confidence: float

@dataclass
class OCRResult:
    words: List[OCRWord]

_doctr_model = None

def preprocess_image(image: Image.Image, 
                     blur_size: int = 5, 
                     use_clahe: bool = True, 
                     clip_limit: float = 2.0, 
                     thresh_method: str = 'otsu', 
                     block_size: int = 11, 
                     c_value: int = 2) -> np.ndarray:
    """
    Membersihkan gambar sebelum masuk ke OCR dengan parameter yang bisa diatur.
    """
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 1. Blur (Jika blur_size > 1)
    if blur_size > 1:
        # Pastikan ukuran ganjil
        if blur_size % 2 == 0: blur_size += 1 
        blur = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    else:
        blur = gray
        
    # 2. CLAHE (Peningkatan Kontras)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
        contrast = clahe.apply(blur)
    else:
        contrast = blur
        
    # 3. Thresholding
    if thresh_method == 'otsu':
        _, thresh = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else: # 'adaptive'
        thresh = cv2.adaptiveThreshold(
            contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, block_size, c_value
        )
        
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

def run_ocr(image: Image.Image, use_preprocessing: bool = True, **preprocess_kwargs) -> OCRResult:
    global _doctr_model
    
    if _doctr_model is None:
        print("Menginisialisasi doctr OCR...")
        _doctr_model = ocr_predictor(pretrained=True)
    
    # PERBAIKAN: Perbaiki rotasi gambar (Portrait/Landscape) sesuai metadata EXIF
    # Ini mencegah gambar yang difoto berdiri menjadi tidur saat diproses
    image = ImageOps.exif_transpose(image)
    
    if use_preprocessing:
        # Meneruskan parameter dari notebook ke fungsi preprocess_image
        img_array = preprocess_image(image, **preprocess_kwargs)
    else:
        img_array = np.array(image)
    
    result = _doctr_model([img_array])
    
    words = []
    height, width, _ = img_array.shape
    
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    text = word.value
                    if not text.strip(): continue
                    
                    (x_min, y_min), (x_max, y_max) = word.geometry
                    
                    x0 = int(x_min * width); y0 = int(y_min * height)
                    x1 = int(x_max * width); y1 = int(y_max * height)
                    bbox = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    
                    words.append(OCRWord(text=text, bbox=bbox, confidence=float(word.confidence)))
                    
    return OCRResult(words=words)