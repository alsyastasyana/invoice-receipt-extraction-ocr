"""Alur unggah, pembacaan, dan konfirmasi struk."""

import hashlib
from io import BytesIO
import mimetypes

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

from ui.api import ApiError
from ui.common import CATEGORIES, amount_value, display_date, invalidate_history, page_heading, rupiah, show_error


MODES = {
    "fast": (
        "LayoutLMv3 + docTR (ML Only)",
        "Pilihan standar untuk membaca foto dan mengambil informasi utama dengan cepat.",
        "Hybrid Pipeline · ML Only", "layoutlm", False, False,
    ),
    "checked": (
        "LayoutLMv3 + docTR (ML + Regex)",
        "Menambahkan aturan pencocokan teks (Regex) untuk membantu memeriksa nominal dan total.",
        "Hybrid Pipeline · ML + Regex", "layoutlm", True, False,
    ),
    "enhanced": (
        "LayoutLMv3 + docTR (Full Pipeline)",
        "ML + Regex + LLM. Memakai bantuan AI tambahan bila diperlukan dan memerlukan layanan AI yang terhubung.",
        "Full Pipeline · ML + Regex + LLM", "layoutlm", True, True,
    ),
    "local": (
        "Ultimate OCR v2 (Local MLLM)",
        "Membaca struk menggunakan model AI lokal di komputer. Persiapan awal dapat lebih lama.",
        "llama.cpp + GGUF", "ultimate_ocr", False, False,
    ),
}
ENGINE_NAMES = {
    "layoutlm": "LayoutLMv3 + docTR",
    "ultimate_ocr_v2": "Ultimate OCR v2 (Local MLLM)",
    "ultimate_ocr": "Ultimate OCR v2 (Local MLLM)",
}
ITEM_COLUMNS = ["name", "category", "item_qty", "item_price", "item_discount"]
PREVIEW_MAX_SIDE = 1100


def scan_state():
    if "receipt_scan" not in st.session_state:
        st.session_state["receipt_scan"] = {
            "upload": None, "upload_version": 0, "revision": 0,
            "result": None, "result_mode": None, "draft": None, "saved": False,
            "review_notice": None,
            "upload_error": None, "scan_error": None, "save_error": None, "duplicate": False,
            "preferences": {"mode": "fast", "preprocessing": True, "blur_size": 3,
                            "clip_limit": 2.0, "threshold": "otsu"},
        }
    state = st.session_state["receipt_scan"]
    for obsolete in ("comparison", "batch", "result_api_seconds"):
        state.pop(obsolete, None)
    return state


def reset_result(state):
    state.update(result=None, result_mode=None, draft=None, saved=False, scan_error=None,
                 save_error=None, duplicate=False, review_notice=None, revision=state["revision"] + 1)


def clear_upload():
    state = scan_state()
    reset_result(state)
    state.update(upload=None, upload_error=None, upload_version=state["upload_version"] + 1)


def make_preview(raw):
    """Siapkan pratinjau ringan tanpa mengubah file asli yang dikirim ke API."""
    with Image.open(BytesIO(raw)) as source:
        orientation = source.getexif().get(274, 1)
        preview = ImageOps.exif_transpose(source).convert("RGB")
        original_size = preview.size
        preview.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
        with BytesIO() as buffer:
            preview.save(buffer, format="JPEG", quality=82, optimize=True)
            compressed = buffer.getvalue()
        if orientation == 1 and preview.size == original_size and source.format in ("JPEG", "PNG") and len(raw) <= len(compressed):
            return raw
        return compressed


def receive_upload(widget_key):
    state = scan_state()
    file = st.session_state.get(widget_key)
    if file is None:
        clear_upload()
        return
    raw = file.getvalue()
    digest = hashlib.md5(raw).hexdigest()  # Format hash yang sudah digunakan pemeriksa duplikat backend.
    if state["upload"] and state["upload"]["hash"] == digest:
        return
    reset_result(state)
    state.update(upload=None, upload_error=None)
    try:
        preview = make_preview(raw)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        state["upload_error"] = ApiError("Foto ini tidak dapat dibuka. Pilih gambar JPG atau PNG yang dapat dibaca.", str(exc))
        return
    mime = file.type if (file.type or "").startswith("image/") else mimetypes.guess_type(file.name)[0]
    state["upload"] = {"name": file.name, "mime": mime or "image/jpeg", "bytes": raw, "hash": digest, "preview": preview}


def workflow(state):
    current = 3 if state["saved"] else 2 if state["result"] else 1
    labels = ("Unggah foto", "Periksa hasil", "Simpan struk")
    parts = []
    for number, label in enumerate(labels, 1):
        complete = state["saved"] or number < current
        active = not state["saved"] and number == current
        style = "done" if complete else "active" if active else "pending"
        status = "Selesai" if complete else "Saat ini" if active else "Berikutnya"
        aria = ' aria-current="step"' if active else ""
        parts.append(f'<li class="receipt-step {style}"{aria}>'
                     f'<span class="step-number" aria-hidden="true">{"✓" if complete else number}</span>'
                     f'<span class="step-copy"><strong>{label}</strong><small>{status}</small></span></li>')
    st.markdown('<ol class="receipt-steps" aria-label="Tahapan pencatatan">' + "".join(parts) + "</ol>", unsafe_allow_html=True)


def preference(state, name):
    key = f"scan_pref_{name}"
    if key not in st.session_state:
        st.session_state[key] = state["preferences"][name]
    return key


def reading_options(state):
    """Tampilkan model, metode ekstraksi, dan penjelasan singkat tiap pilihan."""
    mode = st.selectbox("Cara membaca", list(MODES), format_func=lambda key: MODES[key][0],
                        key=preference(state, "mode"))
    state["preferences"]["mode"] = mode
    _, description, technical, engine, use_regex, use_llm_gate = MODES[mode]
    st.caption(description)

    use_preprocessing, blur_size, clip_limit, thresh_method = False, 3, 2.0, "otsu"
    with st.expander("Pengaturan lanjutan (opsional)"):
        st.caption(f"Metode teknis: {technical}")
        if engine == "layoutlm":
            use_preprocessing = st.checkbox("Perjelas gambar sebelum dibaca", key=preference(state, "preprocessing"),
                                            help="Memperbaiki kontras dan keterbacaan foto. (CLAHE dan threshold)")
            state["preferences"]["preprocessing"] = use_preprocessing
            if use_preprocessing:
                col1, col2 = st.columns(2)
                with col1:
                    blur_size = st.slider("Penghalusan gambar", 1, 9, step=2, key=preference(state, "blur_size"),
                                          help="Blur size. Nilai lebih tinggi mengurangi bintik pada gambar.")
                with col2:
                    clip_limit = st.slider("Penguatan kontras", 1.0, 5.0, step=0.5, key=preference(state, "clip_limit"),
                                           help="Clip limit dalam penyesuaian kontras CLAHE.")
                thresh_method = st.selectbox("Cara memisahkan teks dan latar", ["otsu", "adaptive"],
                                             format_func=lambda value: {"otsu": "Otomatis (Otsu)", "adaptive": "Adaptif"}[value],
                                             key=preference(state, "threshold"))
                state["preferences"].update(blur_size=blur_size, clip_limit=clip_limit, threshold=thresh_method)
        else:
            st.caption("Model ini memproses gambar langsung di CPU. Pengaturan penghalusan dan kontras dikelola oleh metode standar.")

    return mode, {"engine": engine, "use_regex": use_regex, "use_llm_gate": use_llm_gate,
                  "use_preprocessing": use_preprocessing, "blur_size": blur_size,
                  "clip_limit": clip_limit, "thresh_method": thresh_method}


def upload_panel(state):
    with st.container(border=True, key="receipt-photo-panel"):
        st.subheader("Foto struk")
        st.caption("Gunakan foto yang jelas dengan seluruh bagian struk terlihat.")
        key = f"receipt_file_{state['upload_version']}"
        st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png"], key=key,
                         on_change=receive_upload, args=(key,))
        if state["upload_error"]:
            show_error(state["upload_error"])
        upload = state["upload"]
        if upload:
            st.caption(f"Foto aktif: {upload['name']}")
            st.image(upload["preview"], use_container_width=True, caption="Pratinjau foto")
            st.button("Hapus foto", key="clear_receipt_photo", on_click=clear_upload, use_container_width=True,
                      help="Menghapus foto juga mengosongkan hasil yang belum disimpan.")
        else:
            st.caption("Klik Browse files (Pilih foto) atau seret foto ke kotak unggah.")


def reading_panel(api, state):
    with st.container(border=True, key="receipt-reading-panel"):
        st.subheader("Pembacaan struk")
        st.caption("Pilih model dan metode ekstraksi sesuai kebutuhan. Pengaturan awal sudah siap digunakan.")
        mode, options = reading_options(state)
        if mode == "local":
            st.info("Pembacaan berlangsung di komputer ini. Persiapan model pertama kali mungkin membutuhkan beberapa menit.")

        label = "Baca ulang struk" if state["result"] else "Baca struk"
        if state["result"]:
            st.caption("Pembacaan ulang akan mengganti hasil yang belum disimpan ketika pembacaan berhasil.")
        if st.button(label, type="primary", use_container_width=True,
                     disabled=not state["upload"] or state["saved"], key="read_receipt"):
            state["scan_error"] = None
            try:
                with st.spinner("Sedang membaca foto struk. Mohon tunggu..."):
                    result = api.extract(state["upload"], options)
            except ApiError as exc:
                state["scan_error"] = exc
            else:
                reset_result(state)
                state.update(result=result, result_mode=mode)
            st.rerun()
        if state["scan_error"]:
            show_error(state["scan_error"])
            if state["result"]:
                st.caption("Hasil pembacaan sebelumnya masih tersedia di bawah.")
        elif state["result"]:
            st.success("Foto selesai dibaca. [Periksa hasil pembacaan](#periksa-dan-simpan)")
        if not state["upload"]:
            st.caption("Tombol baca aktif setelah foto diunggah.")


def field_text(value):
    if value is None or str(value).strip().lower() in ("unknown", "unknown store", "none", "-"):
        return ""
    return str(value)


def amount_text(value, preserve_input=False):
    amount = amount_value(value)
    if preserve_input or amount is None or amount != round(amount, 2):
        return field_text(value)
    return rupiah(value).replace("Rp", "")


def item_rows(items):
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        category = item.get("category")
        qty = amount_value(item.get("item_qty"))
        discount = amount_value(item.get("item_discount"))
        rows.append({"name": field_text(item.get("name")),
                     "category": category if category in CATEGORIES else "Lainnya",
                     "item_qty": qty if qty is not None else 1,
                     "item_price": amount_value(item.get("item_price")),
                     "item_discount": abs(discount) if discount is not None else 0.0})
    return rows


def edited_records(table):
    return table.astype(object).where(pd.notna(table), None).to_dict(orient="records")


def validate_draft(original_header, header, rows):
    """Validasi data yang masih bisa diperbaiki pengguna sebelum disimpan."""
    total = amount_value(header["total_price"])
    if total is None:
        raise ValueError("Isi total bayar sesuai nominal pada struk.")
    validated_header = {**original_header, **header, "total_price": total,
                        "store_name": header["store_name"].strip() or "Unknown",
                        "receipt_date": header["receipt_date"].strip() or "Unknown"}
    for field, label in (("subtotal", "subtotal"), ("tax_price", "pajak"), ("discount", "diskon")):
        if field not in header:
            continue
        value = amount_value(header[field])
        if field_text(header[field]).strip() and value is None:
            raise ValueError(f"Periksa nominal {label}.")
        validated_header[field] = value

    items = []
    for index, row in enumerate(rows, 1):
        name = field_text(row.get("name")).strip()
        price = amount_value(row.get("item_price"))
        if not name and all(row.get(field) in (None, "") for field in ITEM_COLUMNS):
            continue
        if not name:
            raise ValueError(f"Lengkapi nama produk pada baris {index}.")
        if price is None:
            raise ValueError(f"Lengkapi harga satuan {name} pada baris {index}.")
        qty = amount_value(row.get("item_qty"))
        if qty is None or qty < 1 or not qty.is_integer():
            raise ValueError(f"Jumlah {name} harus berupa bilangan bulat minimal 1.")
        discount = amount_value(row.get("item_discount"))
        category = row.get("category")
        items.append({"name": name, "category": category if category in CATEGORIES else "Lainnya",
                      "item_qty": int(qty), "item_price": price, "item_discount": abs(discount or 0)})
    return {"header": validated_header, "line_items": items}


def review_header_fields(header, revision, preserve_input):
    st.markdown("#### Informasi struk")
    store = st.text_input("Nama toko", field_text(header.get("store_name")), placeholder="Belum terbaca",
                          key=f"receipt_store_{revision}")
    date_value = field_text(header.get("receipt_date"))
    if date_value and not preserve_input:
        date_value = display_date(date_value)
    invoice_keys = [key for key in ("invoice_number", "invoice_num", "invoice_no") if key in header]
    invoice_value = next((field_text(header[key]) for key in invoice_keys if field_text(header[key])), "")
    date_col, invoice_col = st.columns(2)
    with date_col:
        date = st.text_input("Tanggal struk", date_value, placeholder="DD/MM/YYYY",
                             help="Isi sesuai tanggal pada struk.", key=f"receipt_date_{revision}")
    with invoice_col:
        invoice = st.text_input("Nomor struk/invoice (opsional)", invoice_value, placeholder="Jika tercantum",
                                key=f"receipt_invoice_{revision}")

    st.markdown("#### Ringkasan pembayaran")
    subtotal_col, tax_col, discount_col = st.columns(3)
    with subtotal_col:
        subtotal = st.text_input("Subtotal (Rp)", amount_text(header.get("subtotal"), preserve_input),
                                 placeholder="Jika ada", help="Jumlah sebelum pajak atau potongan sesuai struk.",
                                 key=f"receipt_subtotal_{revision}")
    with tax_col:
        tax = st.text_input("Pajak (Rp)", amount_text(header.get("tax_price"), preserve_input),
                            placeholder="Jika ada", key=f"receipt_tax_{revision}")
    with discount_col:
        discount = st.text_input("Diskon total (Rp)", amount_text(header.get("discount"), preserve_input),
                                 placeholder="Jika ada", help="Potongan yang tercantum pada ringkasan struk.",
                                 key=f"receipt_discount_{revision}")
    with st.container(key="review-total"):
        total = st.text_input("Total bayar (Rp)", amount_text(header.get("total_price"), preserve_input),
                              placeholder="Contoh: 40.000", help="Jumlah akhir yang dibayar. Wajib diisi sebelum disimpan.",
                              key=f"receipt_total_{revision}")

    edited_header = {"store_name": store, "receipt_date": date, "total_price": total,
                     "subtotal": subtotal, "tax_price": tax}
    if "discount" in header or discount.strip():
        edited_header["discount"] = discount
    if invoice_keys or invoice.strip():
        for key in invoice_keys or ["invoice_number"]:
            edited_header[key] = invoice.strip()
    return edited_header


def review_item_editor(items, revision):
    st.markdown("#### Daftar produk")
    rows = item_rows(items)
    if rows and all(row["item_price"] is not None and row["item_qty"] >= 1 and float(row["item_qty"]).is_integer()
                    for row in rows):
        item_total = sum(row["item_price"] * row["item_qty"] - row["item_discount"] for row in rows)
        st.caption(f"{len(rows)} baris produk · Total produk setelah diskon item {rupiah(item_total)}.")
    elif rows:
        st.caption(f"{len(rows)} baris produk. Lengkapi jumlah dan harga satuan untuk menghitung total produk.")
    else:
        st.info("Belum ada produk yang terbaca. Tambahkan produk yang tercantum pada foto struk.")

    st.caption("Klik atau ketuk dua kali sel untuk mengedit. Gunakan + untuk menambah produk, pilih baris lalu hapus "
               "jika diperlukan, dan geser tabel untuk melihat seluruh kolom.")
    table = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    for column in ("item_qty", "item_price", "item_discount"):
        table[column] = pd.to_numeric(table[column], errors="coerce").astype(float)
    return st.data_editor(table, use_container_width=True, hide_index=True, num_rows="dynamic",
                          height=min(420, max(150, (len(rows) + 2) * 35)),
                          column_order=["name", "item_qty", "item_price", "item_discount", "category"],
                          key=f"receipt_items_{revision}", column_config={
        "name": st.column_config.TextColumn("Nama produk", width="large"),
        "category": st.column_config.SelectboxColumn("Kategori", width="medium", options=CATEGORIES, default="Lainnya"),
        "item_qty": st.column_config.NumberColumn("Jumlah", width="small", min_value=1, step=1, default=1, format="%g"),
        "item_price": st.column_config.NumberColumn("Harga satuan (Rp)", width="medium", format="%.2f",
                                                   help="Harga untuk satu produk. Masukkan angka, contoh 20000."),
        "item_discount": st.column_config.NumberColumn("Diskon item (Rp)", width="medium", min_value=0, default=0,
                                                      format="%.2f", help="Potongan untuk baris produk tersebut."),
    })


def review_form(api, state):
    result = state["result"]
    draft = state["draft"] or result
    header = draft["header"]
    revision = state["revision"]
    st.subheader("Periksa dan simpan")
    engine = result.get("engine")
    engine_name = ENGINE_NAMES.get(engine, engine or "Belum diketahui")
    st.caption(f"Engine yang digunakan: {engine_name} · {MODES[state['result_mode']][2]}")
    st.caption("Cocokkan informasi dan daftar produk dengan foto struk sebelum menyimpan.")
    total_read = amount_value(header.get("total_price"))
    subtotal_read = amount_value(header.get("subtotal"))
    tax_read = amount_value(header.get("tax_price"))
    with st.container(key="review-feedback"):
        if state.get("review_notice"):
            st.success(state["review_notice"])
        if total_read is None:
            st.warning("Total bayar belum terbaca. Isi nominal sesuai foto sebelum menyimpan.")
        if total_read is not None and subtotal_read == total_read and tax_read and tax_read > 0:
            st.warning("Total bayar sama dengan subtotal, sementara pajak tercatat. Pastikan pajak sudah termasuk atau sesuaikan total dengan foto struk.")
        if result.get("hit_token_limit"):
            st.warning("Sebagian isi struk mungkin belum terbaca. Periksa dan lengkapi daftar produk.")
        if state["save_error"]:
            if state["duplicate"] and state["save_error"].status_code == 409:
                st.warning(state["save_error"].detail or str(state["save_error"]))
            else:
                show_error(state["save_error"])

    with st.form(key=f"receipt_review_{revision}", border=True):
        photo, details = st.columns([1, 2], gap="medium")
        with photo:
            with st.container(key="review-photo"):
                with st.expander("Foto referensi", expanded=True):
                    st.image(state["upload"]["preview"], use_container_width=True)
                    st.caption("Gunakan ikon layar penuh untuk melihat detail foto.")
        with details:
            edited_header = review_header_fields(header, revision, state["draft"] is not None)

        st.divider()
        edited = review_item_editor(draft.get("line_items", []), revision)
        st.divider()
        force = False
        if state["duplicate"]:
            force = st.checkbox("Saya memastikan ini adalah transaksi berbeda dan ingin tetap menyimpannya.",
                                key=f"receipt_force_{revision}")
        st.caption("Gunakan Terapkan koreksi untuk memperbarui ringkasan. Pilih Simpan struk setelah data sesuai.")
        apply_col, save_col = st.columns(2)
        with apply_col:
            applied = st.form_submit_button("Terapkan koreksi", use_container_width=True)
        with save_col:
            submitted = st.form_submit_button("Simpan struk", type="primary", use_container_width=True)

    if applied or submitted:
        rows = edited_records(edited)
        state["draft"] = {"header": edited_header, "line_items": rows}
        state["review_notice"] = None
        try:
            data = validate_draft(result["header"], edited_header, rows)
            if submitted:
                with st.spinner("Sedang menyimpan struk..."):
                    api.save(data, state["upload"]["hash"], force)
        except ValueError as exc:
            state["save_error"] = ApiError(str(exc))
            state["revision"] += 1
        except ApiError as exc:
            state["save_error"] = exc
            state["duplicate"] = exc.status_code == 409 or state["duplicate"]
            invalidate_history()
            state["revision"] += 1
        else:
            if submitted:
                invalidate_history()
                reset_result(state)
                state["saved"] = True
            else:
                if not state["save_error"] or state["save_error"].status_code != 409:
                    state["save_error"] = None
                state["review_notice"] = "Koreksi diterapkan. Periksa ringkasan terbaru, lalu simpan jika sudah sesuai."
                state["revision"] += 1
        st.rerun()


def render(api):
    state = scan_state()
    page_heading("Pindai struk", "Ubah foto struk menjadi catatan pengeluaran yang bisa Anda periksa dan simpan.")
    workflow(state)
    if state["saved"]:
        st.success("Struk berhasil disimpan. Anda dapat membukanya di Riwayat struk.")
        st.button("Pindai struk lain", key="scan_another_receipt", on_click=clear_upload, type="primary")
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        upload_panel(state)
    with right:
        reading_panel(api, state)
    if state["result"]:
        review_form(api, state)
