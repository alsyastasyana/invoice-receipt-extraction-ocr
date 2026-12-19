# Invoice & Receipt AI

**Sistem Ekstraksi Struk dan Invoice**

Aplikasi ini mengekstraksi informasi terstruktur dari foto struk dan invoice menggunakan OCR (Optical Character Recognition) dan model LayoutLMv3 yang telah disesuaikan untuk tugas ini melalui fine-tuning. Aplikasi menyediakan backend FastAPI, antarmuka Streamlit untuk memeriksa hasil ekstraksi, serta perangkat evaluasi untuk mengukur kualitas pembacaan. Antarmuka menggunakan bahasa Indonesia dengan subjudul *Ekstraksi struk dan invoice*.

## Tujuan proyek

Mengembangkan sistem ekstraksi informasi struk dan invoice untuk membantu pengguna mengubah foto bukti transaksi menjadi catatan pengeluaran digital yang dapat diperiksa, dikoreksi, disimpan, dan dicari kembali.

Proyek ini menerapkan OCR, LayoutLMv3, dan Ultimate OCR v2 untuk mengekstraksi informasi transaksi dan produk, menyediakan API serta antarmuka pengguna, dan mengevaluasi kualitas hasil ekstraksi melalui metrik precision, recall, dan F1.

## Anggota tim dan pembagian peran

| Nama anggota | Peran dan kontribusi |
| --- | --- |
| **David Parulian Sinaga Barutu** | Pengembangan OCR docTR dan LayoutLMv3, penyimpanan dan pencarian riwayat struk, serta fitur tanya jawab pengeluaran berbasis RAG. |
| **Salsabila Tasyana (Alsya)** | Pengembangan dan integrasi Ultimate OCR v2 serta pembuatan frontend aplikasi. |

## Fitur utama

- **Pindai struk** — unggah gambar JPG, JPEG, atau PNG dengan ukuran maksimal 20 MB, pilih metode ekstraksi, lalu periksa dan koreksi rincian transaksi serta produk sebelum menyimpan.
- **Riwayat struk** — cari transaksi tersimpan berdasarkan toko, produk, kategori, nomor invoice, tanggal, atau nominal. Pengguna dapat memfilter tanggal, mengurutkan hasil, melihat detail produk, dan menghapus struk.
- **Tanya pengeluaran** — ajukan pertanyaan dalam bahasa sehari-hari mengenai transaksi yang tersimpan melalui kueri SQLite dan Retrieval-Augmented Generation (RAG).
- **API ekstraksi** — akses fungsi ekstraksi, tanya jawab, penyimpanan, riwayat, dan penghapusan struk melalui program.
- **Evaluasi offline** — ukur precision, recall, dan F1 untuk informasi utama struk menggunakan data CORD-v2 yang telah diberi anotasi.

Sistem menerima satu gambar untuk setiap permintaan ekstraksi. Nomor invoice dapat diambil apabila berhasil dikenali. Pelatihan dan evaluasi model saat ini terutama berfokus pada struk.

## Sumber data dan akses hasil

| Sumber data | Penggunaan dan akses |
| --- | --- |
| CORD-v2 | Dataset gambar struk beranotasi untuk pelatihan LayoutLMv3 (800 struk), validasi (100 struk), dan pengujian (100 struk). [Akses dataset di Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2). |
| Contoh gambar struk | Struk simulasi berisi data fiktif untuk mencoba ekstraksi melalui aplikasi atau API. [Lihat contoh gambar](assets/struk_test.png). |

Dataset CORD-v2 dapat dimuat melalui skrip evaluasi atau diunduh dari sumbernya. Hasil pengujian dan analisis model tersedia pada dokumentasi berikut.

- [Model card LayoutLMv3](model_card.md)
- [Laporan evaluasi terbaru](eval/readme_eval.md)
- [Hasil evaluasi ML Only](eval/results/results_ml.json) dan [ML + Regex](eval/results/results_ml_regex.json)

## Metode ekstraksi

| Metode pada antarmuka | Cara kerja | Memerlukan API Groq |
| --- | --- | --- |
| LayoutLMv3 + docTR (ML Only) | docTR membaca teks dan posisi setiap kata (bounding box), lalu LayoutLMv3 mengklasifikasikan informasi keuangan. | Tidak |
| LayoutLMv3 + docTR (ML + Regex) | Menambahkan aturan pencocokan teks dan mekanisme cadangan untuk informasi terstruktur serta produk. | Tidak |
| LayoutLMv3 + docTR (Full Pipeline) | Menambahkan bantuan LLM secara kondisional apabila hasil ekstraksi kurang baik atau struk terdeteksi kompleks. | Untuk bantuan LLM |
| Ultimate OCR v2 (Local MLLM) | Membaca gambar secara lokal menggunakan model multimodal GGUF, kemudian mengubah teks OCR menjadi informasi struk dan daftar produk. | Tidak |

Metode awal pada antarmuka adalah ML Only. Ketiga metode LayoutLMv3 mendukung praproses gambar (preprocessing) opsional berupa peningkatan kontras, Gaussian blur, dan thresholding. Ultimate OCR v2 membaca gambar melalui modelnya sendiri dan menggunakan parser Python untuk mengolah teks OCR, termasuk mengenali kuantitas dan nama produk yang terpotong menjadi beberapa baris.

## Arsitektur sistem

```mermaid
flowchart TD
    UI["Antarmuka Streamlit"] --> API["FastAPI"]
    API --> DOC["OCR docTR + praproses opsional"]
    DOC --> ML["LayoutLMv3 hasil fine-tuning"]
    ML --> RULES["Regex opsional dan bantuan Groq kondisional"]
    API --> UOCR["Ultimate OCR v2 melalui llama.cpp"]
    UOCR --> PARSER["Parser struk Python"]
    RULES --> DATA["Data struk terstruktur"]
    PARSER --> DATA
    DATA --> UI
    UI -->|"Periksa dan simpan"| API
    API --> DB["Data struk SQLite"]
    API --> INDEX["Indeks vektor FAISS"]
    DB --> QA["SQL dan RAG berbasis vektor"]
    INDEX --> QA
    QA --> GROQ["Groq LLM jika diperlukan"]
    QA --> API
```

### Model dan teknologi

| Komponen | Model atau pustaka |
| --- | --- |
| OCR | Model OCR docTR dengan bobot pralatih |
| Klasifikasi token | [davidpsb/layoutlmv3-cord-financial](https://huggingface.co/davidpsb/layoutlmv3-cord-financial), hasil fine-tuning `microsoft/layoutlmv3-base` menggunakan LoRA pada CORD-v2 |
| OCR multimodal lokal | [Ultimate-OCR-v2](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2) dengan [bobot GGUF](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2-GGUF), berjalan melalui llama.cpp pada CPU |
| LLM opsional | Groq, model bawaan `openai/gpt-oss-120b` |
| Embedding teks | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Penyimpanan dan pencarian data | SQLite dan FAISS |

Konfigurasi pelatihan, hasil evaluasi, serta keterbatasan LayoutLMv3 dijelaskan lebih lanjut di [model_card.md](model_card.md).

## Panduan instalasi dan menjalankan aplikasi

### 1. Instal dependensi

Gunakan Python 3.11 atau 3.12. Jalankan perintah berikut melalui PowerShell dari folder utama proyek.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

LayoutLMv3 menggunakan GPU melalui CUDA apabila tersedia dan menggunakan CPU apabila tidak tersedia. Ultimate OCR v2 dikonfigurasi untuk berjalan pada CPU melalui llama.cpp. Koneksi internet diperlukan untuk pengunduhan awal bobot dan aset model yang belum tersedia di cache lokal.

### 2. Konfigurasi integrasi Groq (opsional)

Apabila ingin menggunakan bantuan LLM atau tanya jawab berbasis Groq dan file `.env` belum tersedia, salin [.env.example](.env.example) menjadi `.env` di folder utama proyek.

```powershell
Copy-Item .env.example .env
```

Isi konfigurasi dengan API key Groq milik sendiri.

```dotenv
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Metode ekstraksi lokal dapat digunakan tanpa API key Groq. Simpan API key asli di file lingkungan lokal yang dikecualikan dari Git. Fitur berbasis Groq mengirimkan teks hasil ekstraksi atau konteks transaksi tersimpan yang relevan ke layanan LLM eksternal.

### 3. Jalankan backend (Terminal 1)

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Saat mengembangkan aplikasi, opsi `--reload` dapat digunakan agar backend dimuat ulang secara otomatis ketika kode berubah.

Dokumentasi API interaktif tersedia di [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 4. Jalankan antarmuka aplikasi (Terminal 2)

Buka terminal kedua, aktifkan lingkungan virtual yang sama, lalu jalankan perintah berikut.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Buka aplikasi di [http://localhost:8501](http://localhost:8501). Secara bawaan, antarmuka terhubung ke backend `http://127.0.0.1:8000`. Jika menggunakan alamat backend yang berbeda, atur variabel lingkungan `FIN_DOC_API_URL` pada proses Streamlit sebelum menjalankannya.

Pembacaan struk pertama kali dapat memerlukan waktu tambahan karena proses inisialisasi model. Ultimate OCR v2 secara otomatis menyiapkan aset GGUF dengan versi yang telah ditentukan dan runtime llama.cpp di folder `.ultimate_ocr/` apabila diperlukan.

### 5. Mencoba aplikasi dan melihat hasil ekstraksi

1. Buka halaman **Pindai struk** pada aplikasi.
2. Unggah [contoh gambar struk](assets/struk_test.png) atau foto struk sendiri.
3. Pilih metode ekstraksi, lalu klik **Baca struk**.
4. Periksa hasil pembacaan informasi transaksi dan produk, koreksi bila diperlukan, lalu simpan struk.
5. Buka **Riwayat struk** untuk melihat transaksi tersimpan atau **Tanya pengeluaran** untuk mengajukan pertanyaan mengenai transaksi tersebut.

Hasil pengujian model dapat dilihat langsung melalui [laporan evaluasi](eval/readme_eval.md).

## Referensi API

| Metode HTTP | Endpoint | Fungsi |
| --- | --- | --- |
| GET | `/` | Menampilkan respons awal API |
| POST | `/extract` | Mengekstraksi data struk dari gambar yang diunggah |
| POST | `/ask` | Menjawab pertanyaan mengenai hasil ekstraksi yang dikirimkan |
| POST | `/save` | Menyimpan struk dan produk yang telah diperiksa |
| POST | `/ask_history` | Menjawab pertanyaan tentang transaksi tersimpan melalui SQL atau pencarian vektor |
| GET | `/receipts` | Menampilkan daftar struk tersimpan beserta data terstrukturnya |
| DELETE | `/receipts/{receipt_id}` | Menghapus struk yang tersimpan |
| GET | `/docs` | Menampilkan dokumentasi API interaktif |

### Ekstraksi struk

Endpoint `POST /extract` menerima data unggahan dengan format multipart form data.

| Parameter | Nilai bawaan | Keterangan |
| --- | --- | --- |
| `file` | Wajib diisi | Gambar JPG, JPEG, atau PNG, maksimal 20 MB |
| `engine` | `layoutlm` | `layoutlm` atau `ultimate_ocr` |
| `use_preprocessing` | `true` | Mengaktifkan praproses gambar pada LayoutLMv3 |
| `use_regex` | `true` | Mengaktifkan aturan cadangan berbasis Regex pada LayoutLMv3 |
| `use_llm_gate` | `true` | Mengaktifkan bantuan Groq secara kondisional untuk LayoutLMv3 |
| `blur_size` | `3` | Ukuran kernel Gaussian blur |
| `clip_limit` | `2.0` | Batas peningkatan kontras CLAHE |
| `thresh_method` | `otsu` | Metode thresholding (`otsu` atau `adaptive`) |

Parameter bawaan API mengaktifkan Full Pipeline LayoutLMv3. Antarmuka Streamlit menetapkan parameter sesuai metode yang dipilih, dengan ML Only sebagai pilihan awal. Parameter khusus LayoutLMv3 diabaikan saat menggunakan `engine=ultimate_ocr`.

Contoh penggunaan LayoutLMv3 ML Only.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/extract" -F "file=@assets/struk_test.png" -F "engine=layoutlm" -F "use_regex=false" -F "use_llm_gate=false"
```

Contoh penggunaan Ultimate OCR v2.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/extract" -F "file=@assets/struk_test.png" -F "engine=ultimate_ocr"
```

Contoh respons ketika ekstraksi berhasil. Isi setiap parameter bergantung pada struk yang diunggah.

```json
{
  "filename": "struk_test.png",
  "status": "success",
  "data": {
    "header": {
      "store_name": "Example Store",
      "receipt_date": "2026-12-16",
      "subtotal": 40000,
      "tax_price": 0,
      "total_price": 40000
    },
    "line_items": [
      {
        "name": "Coffee",
        "item_qty": 2,
        "item_price": 20000,
        "item_discount": 0,
        "category": "Minuman"
      }
    ],
    "engine": "layoutlm"
  }
}
```

Ketersediaan dan nilai parameter opsional seperti nomor invoice dan diskon bergantung pada engine serta hasil ekstraksi. Ultimate OCR v2 mengembalikan identitas engine `ultimate_ocr_v2`, teks OCR mentah, dan penanda batas token. Gambar tidak valid mengembalikan HTTP 400. File yang melebihi 20 MB mengembalikan HTTP 413.

### Menyimpan dan menanyakan data struk

| Endpoint | Parameter permintaan JSON | Hasil |
| --- | --- | --- |
| `POST /save` | `data` (informasi utama dan daftar produk), `image_hash` opsional, `force_save` opsional (bawaan false) | Status penyimpanan dan ID struk, atau HTTP 409 jika terdeteksi duplikat |
| `POST /ask` | `question`, `extracted_data` | Jawaban berdasarkan data yang dikirim, menggunakan Groq |
| `POST /ask_history` | `question` | Jawaban, jalur pencarian data, dan metadata sumber yang relevan |

Contoh permintaan pertanyaan mengenai riwayat transaksi.

```json
{
  "question": "Berapa total pengeluaran saya?"
}
```

## Penyimpanan dan pencarian data

Struk dan daftar produk yang telah diperiksa tersimpan di database SQLite `data/runtime/receipts.db`. Indeks vektor beserta metadatanya tersimpan di `data/runtime/vector_store.index` dan `data/runtime/vector_store_meta.json`.

Fitur riwayat menggunakan SQL untuk perhitungan terstruktur yang didukung dan pencarian kemiripan FAISS untuk pertanyaan berdasarkan makna. Groq dapat menghasilkan jawaban dalam bahasa sehari-hari dari data yang ditemukan. Backend berupaya memperbarui indeks pencarian lokal setiap kali struk berhasil disimpan atau dihapus. Apabila indeks perlu dibangun ulang, jalankan perintah berikut.

```powershell
python scripts/rebuild_vector_index.py
```

Database runtime, indeks vektor, serta aset model yang diunduh merupakan file lokal yang dikecualikan dari version control.

## Evaluasi

### Ekstraksi informasi utama struk dengan LayoutLMv3

Evaluasi dijalankan ulang pada 19 Desember 2026 setelah memperbaiki pemrosesan nominal pada hasil ekstraksi LayoutLMv3. Kedua metode memproses seluruh 100 gambar struk CORD-v2 pada CPU dengan bantuan Groq dinonaktifkan. Evaluasi menggunakan `pipeline.ocr_v2` dengan konfigurasi praproses bawaan aplikasi, yaitu Gaussian blur 3, CLAHE clip limit 2.0, dan thresholding Otsu, sesuai konfigurasi evaluasi sebelumnya.

Tabel berikut menunjukkan hasil inferensi terbaru menggunakan [perhitungan F1](eval/metrics.py) saat ini, dibulatkan menjadi tiga angka desimal. F1 mengukur keseimbangan antara ketepatan hasil prediksi (precision) dan kemampuan menemukan data yang seharusnya terdeteksi (recall).

| Informasi yang dievaluasi | Jumlah data referensi valid | F1 ML Only | F1 ML + Regex |
| --- | ---: | ---: | ---: |
| Total harga | 95 | 0.639 | 0.615 |
| Pajak | 40 | 0.000 | 0.475 |
| Subtotal | 64 | 0.427 | 0.489 |
| Diskon | 6 | 0.000 | 0.500 |
| Nama toko | 0 | N/A | N/A |
| Tanggal invoice | 0 | N/A | N/A |
| Nomor invoice | 0 | N/A | N/A |

Evaluasi mengukur kecocokan persis (exact match) pada informasi utama struk setelah normalisasi. Kasus ketika prediksi dan data referensi sama-sama kosong dikecualikan. Nilai yang salah dihitung sebagai false positive dan false negative sekaligus. Jumlah data referensi menunjukkan banyaknya nilai anotasi (ground truth) yang valid. Informasi nominal tersebut sesuai dengan parameter API `total_price`, `tax_price`, `subtotal`, dan `discount`. N/A menandakan bahwa jumlah data referensi valid untuk informasi tersebut adalah nol.

[Perbaikan pemrosesan hasil LayoutLMv3](pipeline/extraction.py) mengambil nominal yang valid dari entitas hasil pembacaan sebelum mengonversinya menggunakan normalisasi nominal bersama. Perbaikan ini menangani label seperti `TOTAL 91000`, pemisah ribuan dan desimal yang umum, kesalahan pengenalan karakter OCR, serta diskon bertanda positif atau negatif. Nilai yang hanya berupa persentase atau tidak terbaca dilewati. Struk uji kedua yang sebelumnya menghasilkan `0.0` untuk `TOTAL 91000` kini berhasil menghasilkan `91000.0` pada ML Only.

| Informasi | F1 ML Only sebelum → sesudah | F1 ML + Regex sebelum → sesudah |
| --- | ---: | ---: |
| Total harga | 0.000 → 0.639 | 0.548 → 0.615 |
| Pajak | 0.000 → 0.000 | 0.467 → 0.475 |
| Subtotal | 0.000 → 0.427 | 0.470 → 0.489 |
| Diskon | 0.000 → 0.000 | 0.500 → 0.500 |

ML Only kini berhasil membaca 47 dari 95 total harga beranotasi dan 19 dari 64 subtotal. ML + Regex berhasil membaca 52 total harga, 14 pajak, 33 subtotal, dan 3 diskon. Recall total harga pada ML + Regex mencapai 0.547 dan pada ML Only mencapai 0.495. ML Only memiliki precision total harga yang lebih tinggi (0.904 dibandingkan 0.703), sehingga F1 total harganya lebih tinggi. Pembacaan pajak dan diskon pada ML Only masih belum menghasilkan kecocokan yang benar.

File hasil evaluasi yang tersedia.

- [ML Only, 100 struk](eval/results/results_ml.json)
- [ML + Regex, 100 struk](eval/results/results_ml_regex.json)
- [ML Only sebelum perbaikan nominal](eval/results/results_ml_before_amount_fix.json) dan [ML + Regex sebelum perbaikan nominal](eval/results/results_ml_regex_before_amount_fix.json).
- [Skrip evaluasi saat ini](eval/eval_harness_v2.py)
- [Hasil historis ML Only](notebooks/eval/results/results_ml.json) dan [hasil historis ML + Regex](notebooks/eval/results/results_ml_regex.json) dari versi pipeline sebelumnya yang menggunakan docTR dasar dan rumus evaluasi lama.

Evaluasi saat ini mengukur kinerja pembacaan informasi utama struk pada CORD-v2. Nama toko, tanggal struk, dan nomor invoice memiliki jumlah data referensi beranotasi nol. Rincian setiap produk berada di luar cakupan metrik ini. Evaluasi ulang 100 struk ini mencakup dua metode LayoutLMv3, dengan Full Pipeline dan Ultimate OCR v2 berada di luar cakupannya.

### Evaluasi parser Ultimate OCR v2

Sebuah evaluasi eksploratif terpisah mencatat hasil dari enam struk lokal yang diberi anotasi secara manual dan memuat 31 baris produk. Seluruh enam struk berhasil diekstraksi menggunakan model OCR lokal dan parser teks Python.

| Informasi | Benar / beranotasi | Akurasi |
| --- | ---: | ---: |
| Nama toko | 4 / 6 | 66.7% |
| Tanggal struk | 2 / 6 | 33.3% |
| Total harga | 6 / 6 | 100% |
| Pajak | 3 / 3 | 100% |
| Subtotal | 2 / 2 | 100% |

Pada evaluasi produk, kriteria kecocokan persis mencakup nama yang telah dinormalisasi, kuantitas, harga satuan, dan diskon. Sebanyak 24 baris produk berhasil dicocokkan secara benar dari 29 baris hasil prediksi dan 31 baris referensi, dengan F1 sebesar 0.800. Pajak dan subtotal hanya dinilai apabila tercantum secara eksplisit dalam anotasi.

Ringkasan agregat parser tersedia di [hasil evaluasi Ultimate OCR v2](eval/results/ultimate_ocr_parser_summary.json). Hasil ini berasal dari sampel pengembangan berukuran kecil dengan kebijakan anotasi dan metrik yang berbeda. Perbandingan akurasi antar engine memerlukan dataset uji independen dan metode penilaian yang konsisten.

### Menjalankan evaluasi

```powershell
python eval/eval_harness_v2.py --mode all --n 100
```

Perintah tersebut mengevaluasi ML Only dan ML + Regex. Untuk mengevaluasi pipeline dengan bantuan Groq secara kondisional, konfigurasikan API key terlebih dahulu, lalu jalankan perintah berikut.

```powershell
python eval/eval_harness_v2.py --mode ml+regex+llm --n 100
```

Gunakan `--n 5` untuk pengujian awal singkat. Jika bagian uji (test split) CORD-v2 sudah diunduh dalam format Parquet, gunakan `--dataset-path path/to/test.parquet` agar evaluasi memakai file lokal. Skrip menyimpan metrik, konfigurasi praproses, dan versi pustaka yang digunakan di `eval/results/`, serta menggantikan file hasil yang telah ada untuk metode yang dipilih.

## Struktur proyek

```text
.
├── app.py                         # Titik masuk aplikasi Streamlit
├── .streamlit/config.toml         # Tema antarmuka dan batas unggah
├── ui/                            # Halaman, komponen bersama, klien API, dan gaya
│   ├── scan.py
│   ├── history.py
│   ├── chat.py
│   ├── common.py
│   ├── api.py
│   └── styles.css
├── api/
│   ├── main.py                    # Endpoint FastAPI
│   └── database.py                # Penyimpanan SQLite
├── pipeline/
│   ├── ocr.py                     # OCR docTR dasar untuk evaluasi
│   ├── ocr_v2.py                  # OCR dan praproses untuk ekstraksi
│   ├── extraction.py              # LayoutLMv3 dan mekanisme cadangan
│   ├── decoder.py                 # Penguraian label token BIO
│   ├── train_utils.py             # Persiapan pelatihan dan label
│   ├── amounts.py                 # Normalisasi nominal
│   ├── ultimate_ocr.py            # OCR multimodal lokal dan parser
│   ├── llm_extraction.py          # Ekstraksi dan tanya jawab dengan Groq
│   ├── sql_rag.py                 # Kueri riwayat terstruktur
│   └── vector_store.py            # Pencarian berdasarkan makna dengan FAISS
├── eval/                          # Metrik, skrip, dan hasil evaluasi
├── notebooks/                     # Eksperimen pelatihan dan evaluasi
├── scripts/                       # Pelatihan, pemeliharaan, dan pengujian regresi
├── assets/                        # Contoh gambar struk sintetis
├── .env.example                   # Contoh konfigurasi tanpa API key asli
├── requirements.txt
└── model_card.md
```

### Pengujian regresi lokal

```powershell
python -X utf8 scripts/cek_perbaikan.py
python -X utf8 -m unittest discover -s scripts -p test_ui.py
python -X utf8 -m unittest discover -s scripts -p test_ultimate_ocr_parser.py
```

Pengujian ini memeriksa proses penguraian teks, penanganan data, serta perilaku antarmuka tertentu. Pengujian tersebut melengkapi evaluasi yang menggunakan dataset beranotasi.

## Link demo aplikasi
https://www.loom.com/share/ccb9bcd2a0624e4db163c8706f758aa5

## Keterbatasan sistem

- Kualitas ekstraksi dipengaruhi kejernihan foto, ketepatan OCR, dan tata letak struk. Periksa tanggal, kuantitas produk, harga, pajak, dan total sebelum menyimpan.
- Pelatihan CORD-v2 berfokus pada struk. Tata letak ritel atau invoice yang belum dikenal mungkin memerlukan koreksi manual.
- LayoutLMv3 memproses maksimal 512 token pada setiap masukan model. Ultimate OCR v2 juga memiliki batas panjang keluaran yang dilaporkan melalui penanda batas token.
- Antarmuka mendukung pengunggahan satu gambar. Pemrosesan dokumen PDF dan dokumen multi-halaman berada di luar implementasi saat ini.
- Aplikasi dikonfigurasi untuk penggunaan lokal tanpa autentikasi pengguna. Data struk tersimpan dapat memuat informasi pribadi atau keuangan.
