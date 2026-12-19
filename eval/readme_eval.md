# Evaluasi Ekstraksi Struk — Invoice & Receipt AI

Dokumen ini menjelaskan metode pengujian, hasil evaluasi terbaru, temuan, dan keterbatasan pipeline ekstraksi informasi struk menggunakan OCR docTR dan LayoutLMv3. Panduan aplikasi tersedia di [README.md](../README.md), sedangkan informasi pelatihan model tersedia di [model_card.md](../model_card.md).

## 1. Konfigurasi evaluasi

Evaluasi terbaru dijalankan pada **19 Desember 2026** setelah memperbaiki pemrosesan nominal hasil LayoutLMv3. Seluruh 100 gambar struk pada bagian pengujian (test split) CORD-v2 diproses pada setiap metode.

```mermaid
flowchart LR
    A["Gambar struk CORD-v2"] --> B["Praproses gambar"]
    B --> C["OCR docTR"]
    C --> D["LayoutLMv3 hasil fine-tuning"]
    D --> E["Normalisasi nominal"]
    E -->|"ML Only"| F["Hasil ekstraksi"]
    E -->|"ML + Regex"| G["Mekanisme cadangan Regex"]
    G --> F
    F --> H["Evaluasi dengan data referensi"]
```

| Komponen | Konfigurasi |
| --- | --- |
| Dataset | [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), test split |
| Revisi dataset | `7f0115a4b758a71d6473b8d085751692da2fef98` |
| Jumlah sampel | 100 struk per metode |
| Model | `davidpsb/layoutlmv3-cord-financial` |
| OCR | `pipeline.ocr_v2` (docTR) |
| Praproses gambar | Aktif |
| Gaussian blur | 3 |
| CLAHE clip limit | 2.0 |
| Thresholding | Otsu |
| Perangkat inferensi | CPU |
| Versi pustaka | PyTorch 2.14.0+cpu, transformers 4.57.6, docTR 0.9.0, datasets 5.0.1 |
| Bantuan Groq (LLM gate) | Dinonaktifkan pada kedua metode |

Evaluasi mencakup dua konfigurasi berikut.

- **ML Only** (`ml`) — docTR, LayoutLMv3, dan pemrosesan hasil model.
- **ML + Regex** (`ml+regex`) — pipeline ML Only dengan tambahan mekanisme ekstraksi cadangan berbasis Regex.

Full Pipeline (ML + Regex + LLM) dan Ultimate OCR v2 berada di luar cakupan evaluasi 100 struk ini. Hasil eksploratif parser Ultimate OCR v2 pada enam struk lokal tersedia secara terpisah di [README.md](../README.md#evaluasi-parser-ultimate-ocr-v2) dan [ringkasan agregat hasil evaluasi](results/ultimate_ocr_parser_summary.json).

## 2. Metode penilaian

Evaluasi menggunakan kecocokan persis (exact match) setelah normalisasi nilai. Setiap hasil dibandingkan dengan data referensi yang telah diberi anotasi (ground truth atau GT).

| Kategori | Keterangan |
| --- | --- |
| `correct` | Nilai prediksi sesuai dengan referensi. |
| `missed` | Referensi tersedia, tetapi nilai prediksi kosong atau tidak dapat dinormalisasi. |
| `wrong_value` | Nilai prediksi dan referensi tersedia, tetapi nilainya berbeda. |
| `wrong_label_token` | Referensi nominal tersedia, tetapi prediksi berupa teks yang tidak memiliki digit, seperti TOTAL. |
| `extra` | Terdapat nilai prediksi ketika referensi kosong. |
| `both_null` | Prediksi dan referensi sama-sama kosong. Kategori ini dikecualikan dari perhitungan metrik. |

Rumus perhitungan di [metrics.py](metrics.py) diringkas di bawah ini.

```text
TP = correct
FP = wrong_value + wrong_label_token + extra
FN = missed + wrong_value + wrong_label_token

Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 × Precision × Recall / (Precision + Recall)
```

Precision mengukur ketepatan prediksi yang dihasilkan, recall mengukur kemampuan menemukan nilai referensi secara benar, dan F1 mengukur keseimbangan keduanya. Nilai metrik berada pada rentang 0 hingga 1. Jumlah GT valid dihitung sebagai TP + FN. Nilai N/A digunakan dalam tabel untuk informasi dengan jumlah GT valid nol.

## 3. Hasil evaluasi terbaru (100 struk)

| Informasi | GT valid | ML Only P | R | F1 | ML + Regex P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total harga (`total_amount`) | 95 | 0.904 | 0.495 | 0.639 | 0.703 | 0.547 | 0.615 |
| Pajak (`tax_amount`) | 40 | 0.000 | 0.000 | 0.000 | 0.737 | 0.350 | 0.475 |
| Subtotal (`subtotal`) | 64 | 0.760 | 0.297 | 0.427 | 0.465 | 0.516 | 0.489 |
| Diskon (`discount`) | 6 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 |
| Nama toko (`store_name`) | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Tanggal invoice (`date`) | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Nomor invoice (`invoice_number`) | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

P = precision, R = recall. Nilai ditampilkan dengan pembulatan tiga angka desimal dan bersumber dari [hasil ML Only](results/results_ml.json) serta [hasil ML + Regex](results/results_ml_regex.json).

### Jumlah prediksi menurut kategori

| Metode | Informasi | Correct | Missed | Wrong value | Wrong label token | Extra | Both null |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ML Only | Total harga | 47 | 45 | 3 | 0 | 2 | 3 |
| ML Only | Pajak | 0 | 39 | 1 | 0 | 0 | 60 |
| ML Only | Subtotal | 19 | 39 | 6 | 0 | 0 | 36 |
| ML Only | Diskon | 0 | 6 | 0 | 0 | 0 | 94 |
| ML + Regex | Total harga | 52 | 23 | 20 | 0 | 2 | 3 |
| ML + Regex | Pajak | 14 | 22 | 4 | 0 | 1 | 59 |
| ML + Regex | Subtotal | 33 | 18 | 13 | 0 | 25 | 11 |
| ML + Regex | Diskon | 3 | 3 | 0 | 0 | 3 | 91 |

Setiap baris mencakup 100 sampel. Tiga informasi dengan GT valid nol (nama toko, tanggal, dan nomor invoice) memiliki 100 kasus `both_null` pada masing-masing metode.

### Waktu ekstraksi pada evaluasi offline

| Metode | Median (ms) | Persentil ke-95 (ms) |
| --- | ---: | ---: |
| ML Only | 2315.7 | 2807.7 |
| ML + Regex | 2377.6 | 2788.3 |

Pengukuran dilakukan pada CPU dengan inferensi satu gambar per sampel. Waktu mencakup OCR, praproses gambar, dan ekstraksi, termasuk inisialisasi model apabila terjadi dalam pengukuran. Angka ini merupakan catatan evaluasi offline dari perangkat dan konfigurasi tersebut.

## 4. Dampak perbaikan normalisasi nominal

Sebelum perbaikan, pipeline LayoutLMv3 dapat menghasilkan entitas seperti `TOTAL 91000`, tetapi proses konversi nominal mengubahnya menjadi `0.0`. Perbaikan pada [pipeline/extraction.py](../pipeline/extraction.py) memilih nominal yang valid dari teks hasil model sebelum melakukan normalisasi. Pengujian ulang struk kedua berhasil menghasilkan `91000.0`, sesuai dengan anotasi struk tersebut.

Tabel berikut membandingkan F1 sebelum dan sesudah perbaikan dengan dataset, model, konfigurasi OCR, perangkat, dan rumus evaluasi yang sama.

| Informasi | ML Only sebelum | ML Only sesudah | ML + Regex sebelum | ML + Regex sesudah |
| --- | ---: | ---: | ---: | ---: |
| Total harga | 0.000 | 0.639 | 0.548 | 0.615 |
| Pajak | 0.000 | 0.000 | 0.467 | 0.475 |
| Subtotal | 0.000 | 0.427 | 0.470 | 0.489 |
| Diskon | 0.000 | 0.000 | 0.500 | 0.500 |

Hasil sebelum perbaikan tersedia di [hasil ML Only sebelumnya](results/results_ml_before_amount_fix.json) dan [hasil ML + Regex sebelumnya](results/results_ml_regex_before_amount_fix.json).

## 5. Temuan utama

### Ekstraksi total harga

ML Only memperoleh F1 0.639 dengan 47 dari 95 nilai referensi yang benar. ML + Regex menemukan lebih banyak nilai benar (52 dari 95) dengan recall 0.547. Namun, ML + Regex juga menghasilkan 20 nilai yang salah dibandingkan 3 pada ML Only, sehingga precision dan F1 total harganya lebih rendah.

### Ekstraksi pajak

ML Only belum menemukan nilai pajak yang benar pada 40 sampel dengan GT valid. ML + Regex menghasilkan 14 nilai benar, 22 nilai terlewat, dan 4 nilai salah. F1 mencapai 0.475. Pembacaan pajak masih memerlukan perhatian karena recall hanya 0.350.

### Ekstraksi subtotal

ML + Regex menghasilkan 33 subtotal benar dengan F1 0.489, sedangkan ML Only menghasilkan 19 subtotal benar dengan F1 0.427. Mekanisme cadangan juga menghasilkan 25 prediksi ketika referensi subtotal kosong, sehingga precision ML + Regex hanya 0.465.

### Ekstraksi diskon

ML + Regex menghasilkan 3 dari 6 diskon beranotasi secara benar dengan F1 0.500, sedangkan ML Only belum menghasilkan kecocokan yang benar. Jumlah referensi diskon yang kecil perlu dipertimbangkan saat menafsirkan hasil.

## 6. Keterbatasan evaluasi

- CORD-v2 terutama mencakup struk. Dataset invoice atau struk dengan jenis tata letak lain diperlukan untuk mengukur generalisasi model.
- Nama toko, tanggal, dan nomor invoice tidak memiliki GT valid pada bagian uji ini. Akurasi ketiga informasi tersebut memerlukan dataset beranotasi yang sesuai.
- Evaluasi mengukur informasi utama struk. Akurasi nama produk, kuantitas, harga satuan, dan diskon per produk memerlukan evaluasi tersendiri.
- Normalisasi nominal pada evaluator mengabaikan tanda minus sehingga metrik ini tidak menguji ketepatan tanda positif atau negatif.
- Full Pipeline menggunakan bantuan LLM secara kondisional. Performanya memerlukan pengujian tersendiri.
- Waktu ekstraksi dari evaluasi CPU ini berlaku pada konfigurasi pengujian yang digunakan. Performa pada perangkat atau versi pustaka lain dapat berbeda.

## 7. Menjalankan ulang evaluasi

Jalankan perintah berikut dari folder utama proyek setelah menginstal dependensi.

```powershell
python eval/eval_harness_v2.py --mode all --n 100
```

Opsi `--mode all` menjalankan ML Only dan ML + Regex. Gunakan opsi `--n 5` untuk pengujian awal singkat.

Apabila dataset CORD-v2 sudah tersimpan secara lokal, gunakan opsi `--dataset-path` agar skrip membaca file Parquet tersebut. Contoh perintah yang digunakan untuk evaluasi terbaru.

```powershell
python eval/eval_harness_v2.py --mode all --n 100 --dataset-path 'data/evaluation/cord-v2/data/test-00000-of-00001-9c204eb3f4e11791.parquet'
```

Untuk menguji Full Pipeline, siapkan API key Groq terlebih dahulu lalu jalankan perintah berikut.

```powershell
python eval/eval_harness_v2.py --mode ml+regex+llm --n 100
```

Hasil otomatis disimpan ke folder `eval/results/`. Menjalankan ulang suatu metode akan menggantikan file hasil metode tersebut.

## 8. Sumber hasil dan kode evaluasi

- [Hasil ML Only terbaru](results/results_ml.json)
- [Hasil ML + Regex terbaru](results/results_ml_regex.json)
- [Hasil ML Only sebelum perbaikan nominal](results/results_ml_before_amount_fix.json)
- [Hasil ML + Regex sebelum perbaikan nominal](results/results_ml_regex_before_amount_fix.json)
- [Skrip evaluasi](eval_harness_v2.py)
- [Implementasi metrik](metrics.py)

Hasil historis [ML Only](../notebooks/eval/results/results_ml.json) dan [ML + Regex](../notebooks/eval/results/results_ml_regex.json) berasal dari versi pipeline sebelumnya yang menggunakan docTR dasar dan rumus penilaian lama. Hasil tersebut tetap menjadi arsip referensi.

## 9. Rencana pengembangan

- Mengevaluasi aturan konsistensi antar nominal, dengan memperhitungkan pajak, diskon, dan biaya tambahan yang tercantum pada struk.
- Menguji Full Pipeline dengan konfigurasi dan data uji yang sama untuk mengetahui pengaruh bantuan LLM terhadap kualitas ekstraksi.
- Mengevaluasi akurasi rincian produk serta memperluas dataset beranotasi untuk struk ritel dan invoice dengan variasi tata letak.
- Mengukur kemungkinan optimasi pemrosesan batch atau format inferensi lain berdasarkan profil performa aktual.
