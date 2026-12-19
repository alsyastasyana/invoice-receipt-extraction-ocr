# Invoice & Receipt AI

Sistem ekstraksi informasi struk dan invoice menggunakan OCR,
LayoutLMv3, dan Ultimate OCR v2.

## Anggota tim dan pembagian peran

| Nama anggota | Peran dan kontribusi |
| --- | --- |
| **David Parulian Sinaga Barutu** | Pengembangan OCR docTR dan LayoutLMv3, penyimpanan dan pencarian riwayat struk, serta fitur tanya jawab pengeluaran berbasis RAG. |
| **Salsabila Tasyana (Alsya)** | Pengembangan dan integrasi Ultimate OCR v2 serta pembuatan frontend aplikasi. |

## Fitur

- Ekstraksi informasi transaksi dan produk.
- Pemeriksaan dan koreksi hasil ekstraksi.
- Penyimpanan dan pencarian riwayat struk.
- Tanya jawab pengeluaran berbasis RAG.
- Evaluasi model menggunakan dataset CORD-v2.

## Teknologi

Python, LayoutLMv3, docTR, Ultimate OCR v2, FastAPI,
Streamlit, SQLite, FAISS, dan Groq.

## Dokumentasi

- [Model Card](model_card.md)
- [Hasil Evaluasi](eval/readme_eval.md)
