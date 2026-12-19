---
base_model: microsoft/layoutlmv3-base
library_name: transformers
pipeline_tag: token-classification
tags:
  - layoutlmv3
  - lora
  - document-extraction
  - receipt
  - invoice
datasets:
  - naver-clova-ix/cord-v2
---

# LayoutLMv3 untuk Invoice & Receipt AI

## Deskripsi model

Komponen LayoutLMv3 pada **Invoice & Receipt AI** merupakan model klasifikasi token (token classification) hasil fine-tuning dari `microsoft/layoutlmv3-base` menggunakan metode Low-Rank Adaptation (LoRA) pada dataset struk CORD-v2.

Aplikasi memuat model dan processor dari [davidpsb/layoutlmv3-cord-financial](https://huggingface.co/davidpsb/layoutlmv3-cord-financial). Proyek ini juga menyediakan kode pelatihan dan prosedur penggabungan adapter LoRA dengan model dasar.

Model memprediksi label semantik berdasarkan gambar dokumen, kata-kata hasil OCR, serta koordinatnya. Pipeline ekstraksi aplikasi menguraikan label tersebut menjadi informasi utama struk dan baris produk yang terstruktur.

## Tujuan penggunaan

- Mengekstraksi informasi keuangan dari foto struk dan tata letak invoice yang didukung.
- Mengisi informasi transaksi seperti nama toko, tanggal, nomor invoice, subtotal, diskon, pajak, dan total harga.
- Mengekstraksi informasi produk, termasuk nama, kuantitas, dan harga, yang kemudian diperiksa dan dikoreksi oleh pengguna melalui aplikasi.

Bukti pelatihan dan evaluasi saat ini terutama mencakup struk. Tata letak invoice dan informasi yang belum terwakili dalam dataset memerlukan validasi terpisah untuk mengetahui tingkat akurasinya.

## Pelatihan model

### Dataset dan praproses

Data pelatihan bersumber dari [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), yang berisi gambar struk beranotasi dan label semantik pada tingkat kata.

| Pembagian dataset | Jumlah struk |
| --- | ---: |
| Pelatihan (train) | 800 |
| Validasi (validation) | 100 |
| Pengujian (test) | 100 |

Saat pelatihan, kata-kata beranotasi beserta koordinat segiempatnya dikonversi menjadi masukan LayoutLMv3. Koordinat dinormalisasi ke skala 0–1000 dan label dikodekan dalam format BIO. Panjang masukan disesuaikan hingga 512 token melalui penambahan padding atau pemotongan token.

### Skema label

Model menggunakan 31 label yang terdiri dari satu label di luar entitas (`O`), serta label awal entitas (`B-`) dan label lanjutan entitas (`I-`) untuk masing-masing dari 15 kategori informasi berikut.

| Informasi dokumen | Informasi produk | Ringkasan transaksi |
| --- | --- | --- |
| VENDOR_NAME | ITEM_NAME | SUBTOTAL |
| INVOICE_NUM | ITEM_NUM | DISCOUNT |
| INVOICE_DATE | ITEM_QTY | TAX_PRICE |
| | UNIT_PRICE | TOTAL_PRICE |
| | ITEM_PRICE | TOTAL_QTY |
| | ITEM_SUBTOTAL | |
| | ITEM_DISCOUNT | |

Skema label menentukan kategori yang dapat diprediksi oleh model. Beberapa kategori informasi utama dokumen memiliki jumlah data referensi beranotasi nol dalam bagian uji CORD-v2. Akurasi setiap kategori perlu dibuktikan melalui evaluasi.

### Konfigurasi pelatihan

| Parameter | Nilai |
| --- | --- |
| Model dasar | `microsoft/layoutlmv3-base` |
| Tugas | Klasifikasi token |
| Metode fine-tuning | LoRA (PEFT) |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.1 |
| Modul target | `query`, `value` |
| Learning rate | 5e-5 |
| Warmup ratio | 0.1 |
| Batch size per perangkat | 2 |
| Gradient accumulation | 8 |
| Batch size efektif per perangkat | 16 |
| Konfigurasi presisi | FP32 |
| Jumlah epoch | 6 |
| Jumlah langkah pelatihan tercatat | 300 |
| Panjang urutan maksimum | 512 token |
| Pemilihan checkpoint | F1 validasi tertinggi |

Referensi kode pelatihan dan ekspor model.

- [Skrip pelatihan](scripts/train_lora.py)
- [Notebook pelatihan](notebooks/01_trainlmv3.ipynb)
- [Persiapan dataset dan pemetaan label](pipeline/train_utils.py)
- [Skrip penggabungan adapter dan ekspor ke Hugging Face](scripts/pushing_preprocessor_file_to_hf.py)

## Evaluasi

### Validasi klasifikasi token

Checkpoint pelatihan yang tercatat secara lokal pada epoch ke-6 (langkah ke-300) menghasilkan metrik validasi berikut menggunakan seqeval pada kata-kata dokumen yang telah diberi anotasi.

| Metrik | Nilai |
| --- | ---: |
| Precision | 0.6430 |
| Recall | 0.7495 |
| F1 | 0.6922 |
| Validation loss | 0.8345 |

Metrik tersebut mengukur kemampuan model mengenali entitas pada tahap validasi menggunakan masukan kata beranotasi. Status checkpoint tersimpan secara lokal di `layoutlmv3-cord-lora/checkpoint-300/trainer_state.json` apabila artefak pelatihan tersedia.

### Evaluasi ekstraksi informasi utama struk secara end-to-end

Evaluasi end-to-end dijalankan ulang pada 19 Desember 2026 setelah memperbaiki pemrosesan nominal pada pipeline aplikasi. Evaluasi menggunakan seluruh 100 gambar uji CORD-v2 dan membandingkan ML Only dengan ML + Regex. Bantuan LLM dinonaktifkan pada kedua metode. Dataset, model, konfigurasi OCR, runtime, dan cara penilaian sesuai dengan evaluasi sebelumnya.

Evaluasi menggunakan test split CORD-v2 revisi `7f0115a4b758a71d6473b8d085751692da2fef98`, checkpoint LayoutLMv3 yang tersimpan dalam cache lokal dari `davidpsb/layoutlmv3-cord-financial`, serta `pipeline.ocr_v2` dengan Gaussian blur 3, CLAHE clip limit 2.0, dan thresholding Otsu. Runtime CPU menggunakan PyTorch 2.14.0+cpu, transformers 4.57.6, docTR 0.9.0, dan datasets 5.0.1.

Hasil berikut berasal dari inferensi terbaru menggunakan [metrik evaluasi kecocokan persis](eval/metrics.py) saat ini. Nilainya dibulatkan menjadi tiga angka desimal.

| Informasi | Jumlah referensi | ML Only P | R | F1 | ML + Regex P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total harga | 95 | 0.904 | 0.495 | 0.639 | 0.703 | 0.547 | 0.615 |
| Pajak | 40 | 0.000 | 0.000 | 0.000 | 0.737 | 0.350 | 0.475 |
| Subtotal | 64 | 0.760 | 0.297 | 0.427 | 0.465 | 0.516 | 0.489 |
| Diskon | 6 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 |
| Nama toko | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Tanggal invoice | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Nomor invoice | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

P (precision) menunjukkan proporsi prediksi yang benar dari seluruh prediksi yang dihasilkan. R (recall) menunjukkan proporsi nilai referensi yang berhasil ditemukan secara benar. F1 mengukur keseimbangan antara precision dan recall. Jumlah referensi merupakan jumlah struk yang memiliki nilai anotasi (ground truth) valid setelah normalisasi untuk informasi tersebut. Evaluator mengecualikan nilai prediksi dan referensi yang sama-sama kosong. Nilai yang salah dihitung sebagai false positive dan false negative sekaligus. N/A menandakan bahwa kategori tersebut memiliki jumlah referensi valid nol.

Evaluasi sebelumnya mencatat nol kecocokan nominal yang benar pada ML Only. Pemeriksaan menemukan bahwa entitas nominal dengan label seperti `TOTAL 91000` dikonversi menjadi nol. [Perbaikan pemrosesan hasil ekstraksi](pipeline/extraction.py) memilih token nominal yang valid dari entitas tersebut dan meneruskannya ke fungsi normalisasi nominal bersama. Pengujian ulang pada struk kedua kini menghasilkan `91000.0`, sesuai data referensinya. Nilai nol yang berhasil dikenali tetap dipertahankan, sedangkan entitas yang tidak terbaca atau hanya berisi persentase dilewati.

Dibandingkan evaluasi sebelumnya, F1 total harga pada ML Only naik dari 0.000 menjadi 0.639 dan F1 subtotal naik dari 0.000 menjadi 0.427. Pada ML + Regex, F1 naik dari 0.548 menjadi 0.615 untuk total harga, dari 0.467 menjadi 0.475 untuk pajak, dan dari 0.470 menjadi 0.489 untuk subtotal. F1 diskon tetap 0.000 pada ML Only dan 0.500 dengan bantuan Regex.

Pipeline ML Only terbaru berhasil membaca 47 total harga dan 19 subtotal secara tepat. ML + Regex berhasil membaca 52 total harga, 14 pajak, 33 subtotal, dan 3 diskon. Mekanisme cadangan Regex menghasilkan lebih banyak total harga yang benar dan lebih banyak nilai yang salah, sehingga precision dan F1 untuk total harga lebih rendah dibandingkan ML Only. Skor end-to-end ini mencakup OCR, penguraian label token, dan konversi nominal. F1 validasi klasifikasi token pada bagian sebelumnya mengukur tugas pengenalan entitas yang berbeda.

Evaluasi mengukur kecocokan persis informasi utama struk. Rincian setiap baris produk berada di luar cakupan metrik ini. Skrip evaluasi kini menerima parameter `receipt_date` dari API. Nama toko, tanggal, dan nomor invoice memiliki jumlah data referensi beranotasi nol pada bagian uji tersebut.

Sumber hasil evaluasi.

- [Hasil ML Only, 100 struk](eval/results/results_ml.json)
- [Hasil ML + Regex, 100 struk](eval/results/results_ml_regex.json)
- [Hasil ML Only sebelum perbaikan nominal](eval/results/results_ml_before_amount_fix.json)
- [Hasil ML + Regex sebelum perbaikan nominal](eval/results/results_ml_regex_before_amount_fix.json)
- [Skrip evaluasi saat ini](eval/eval_harness_v2.py)

Hasil historis [ML Only](notebooks/eval/results/results_ml.json) dan [ML + Regex](notebooks/eval/results/results_ml_regex.json) disimpan sebagai referensi. Evaluasi tersebut menggunakan docTR dasar, versi pipeline ekstraksi sebelumnya, dan rumus penilaian lama. Evaluasi sekarang mengukur dampak gabungan implementasi OCR dan ekstraksi terbaru. Full Pipeline dan Ultimate OCR v2 berada di luar cakupan evaluasi ulang ini.

## Inferensi dalam aplikasi

Saat aplikasi berjalan, API menggunakan docTR untuk mendeteksi kata dan koordinatnya, menerapkan praproses gambar opsional, serta memberikan kata dan bounding box yang telah dinormalisasi kepada processor LayoutLMv3 dengan OCR internal dinonaktifkan. Model klasifikasi menggunakan CUDA jika tersedia dan CPU jika CUDA tidak tersedia. Prediksi label BIO kemudian diuraikan menjadi informasi terstruktur.

Terdapat tiga konfigurasi yang menggunakan model ini.

1. **ML Only** — docTR dan LayoutLMv3.
2. **ML + Regex** — menambahkan mekanisme cadangan berbasis aturan pencocokan teks.
3. **Full Pipeline** — menambahkan bantuan Groq LLM secara kondisional.

**Ultimate OCR v2** merupakan engine ekstraksi multimodal tambahan pada aplikasi yang memiliki model dan parser teks Python sendiri. Hasilnya berada di luar evaluasi LayoutLMv3 yang dilaporkan pada dokumen ini. Panduan instalasi, penggunaan API, dan pilihan metode ekstraksi tersedia di [README](README.md).

## Keterbatasan dan penggunaan yang bertanggung jawab

- Model dilatih menggunakan tata letak struk dari CORD-v2. Jenis toko, format invoice, bahasa, atau istilah pajak yang berbeda dapat menurunkan kualitas ekstraksi.
- Kesalahan OCR akibat gambar buram, bayangan, cetakan pudar, atau gambar terpotong dapat memengaruhi hasil ekstraksi.
- Model klasifikasi memproses maksimal 512 token pada setiap masukan, sehingga sebagian informasi pada dokumen panjang dapat terpotong.
- Evaluasi informasi utama CORD-v2 yang tercatat memiliki jumlah data referensi beranotasi nol untuk nama toko, tanggal invoice, dan nomor invoice. Tingkat akurasi ketiga informasi tersebut memerlukan evaluasi dengan data referensi yang sesuai.
- Nama produk, kuantitas, dan harga satuan memerlukan evaluasi tersendiri pada tingkat produk. Evaluasi total struk hanya mengukur informasi nominal terkait transaksi.
- Hasil ekstraksi perlu diperiksa terhadap struk asli sebelum disimpan atau digunakan dalam pelaporan keuangan. Foto struk dan data transaksi tersimpan dapat memuat informasi sensitif.
