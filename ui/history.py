"""Riwayat struk, pencarian, dan detail transaksi tersimpan."""

from datetime import date, datetime
from html import escape

import pandas as pd
import streamlit as st

from ui.api import ApiError
from ui.common import amount_value, display_date, history_cache, invalidate_history, load_history, page_heading, rupiah, show_error

PAGE_SIZE = 8
SORT_OPTIONS = ("Terakhir disimpan", "Tanggal struk terbaru", "Tanggal struk terlama", "Nominal terbesar", "Nominal terkecil")


def receipt_header(record):
    return (record.get("data") or {}).get("header") or {}


def store_label(header):
    name = header.get("store_name")
    if not name or str(name).strip().lower() in ("unknown", "unknown store", "-"):
        return "Toko belum diketahui"
    return str(name)


def invoice_number(header):
    for field in ("invoice_number", "invoice_num", "invoice_no"):
        value = header.get(field)
        if value is not None and str(value).strip().casefold() not in ("", "unknown", "none", "-"):
            return str(value)
    return ""


def receipt_items(record):
    return [item for item in (record.get("data") or {}).get("line_items", []) or [] if isinstance(item, dict)]


def transaction_date(record):
    for value in (record.get("receipt_date"), receipt_header(record).get("receipt_date")):
        if not value:
            continue
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text).date()
        except ValueError:
            pass
        for pattern in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y"):
            try:
                return datetime.strptime(text, pattern).date()
            except ValueError:
                continue
    return None


def transaction_date_label(record):
    parsed = transaction_date(record)
    if parsed:
        return parsed.strftime("%d/%m/%Y")
    return display_date(record.get("receipt_date") or receipt_header(record).get("receipt_date"))


def saved_date_label(record):
    value = record.get("upload_date")
    if value and len(str(value)) > 10:
        try:
            return datetime.fromisoformat(str(value)).strftime("%d/%m/%Y · %H:%M")
        except ValueError:
            pass
    return display_date(value)


def search_text(record):
    header = receipt_header(record)
    total = amount_value(header.get("total_price"))
    parsed = transaction_date(record)
    values = [store_label(header), invoice_number(header), record.get("id"), transaction_date_label(record),
              record.get("receipt_date"), header.get("receipt_date"), record.get("upload_date"),
              saved_date_label(record), rupiah(header.get("total_price")), total]
    if record.get("id") is not None:
        values.append(f"#{record['id']}")
    if parsed:
        values.extend((parsed.isoformat(), parsed.strftime("%d-%m-%Y")))
    for item in receipt_items(record):
        values.extend((item.get("name"), item.get("category")))
    return " ".join(str(value) for value in values if value is not None).casefold()


def filter_receipts(records, query, dates):
    terms = query.casefold().split()
    filtered = []
    for record in records:
        if terms:
            searchable = search_text(record)
            if not all(term in searchable for term in terms):
                continue
        if dates:
            parsed = transaction_date(record)
            if parsed is None or not dates[0] <= parsed <= dates[-1]:
                continue
        filtered.append(record)
    return filtered


def sort_receipts(records, order):
    latest_first = sorted(records, key=lambda record: record.get("id") or 0, reverse=True)
    if order == SORT_OPTIONS[0]:
        return latest_first
    if order in ("Tanggal struk terbaru", "Tanggal struk terlama"):
        ranked = [(transaction_date(record), record) for record in latest_first]
    else:
        ranked = [(amount_value(receipt_header(record).get("total_price")), record) for record in latest_first]
    known = [(value, record) for value, record in ranked if value is not None]
    known.sort(key=lambda pair: pair[0], reverse=order in ("Tanggal struk terbaru", "Nominal terbesar"))
    return [record for _, record in known] + [record for value, record in ranked if value is None]


def product_details(record):
    rows = []
    totals = []
    for item in receipt_items(record):
        quantity = amount_value(item.get("item_qty", 1))
        price = amount_value(item.get("item_price"))
        raw_discount = item.get("item_discount")
        discount = 0.0 if raw_discount in (None, "") else amount_value(raw_discount)
        line_total = quantity * price - abs(discount) if all(value is not None for value in (quantity, price, discount)) else None
        totals.append(line_total)
        rows.append({"Nama produk": item.get("name") or "—",
                     "Jumlah": int(quantity) if quantity is not None and quantity.is_integer() else quantity,
                     "Harga satuan": rupiah(price),
                     "Diskon item": rupiah(abs(discount) if raw_discount not in (None, "") and discount is not None else None),
                     "Total item": rupiah(line_total), "Kategori": item.get("category") or "—"})

    st.markdown("#### Daftar produk")
    if not rows:
        st.info("Belum ada produk tercatat pada struk ini.")
        return
    summary = f"{len(rows)} baris produk"
    if all(value is not None for value in totals):
        summary += f" · Total produk setelah diskon item {rupiah(sum(totals))}"
    st.caption(summary)
    table = pd.DataFrame(rows)
    table["Jumlah"] = pd.to_numeric(table["Jumlah"], errors="coerce")
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Nama produk": st.column_config.TextColumn(width="medium"),
                                "Jumlah": st.column_config.NumberColumn(width="small", format="%g"),
                                "Harga satuan": st.column_config.TextColumn(help="Harga untuk satu unit produk."),
                                "Total item": st.column_config.TextColumn(help="Jumlah × harga satuan dikurangi diskon item.")})
    st.caption("Geser tabel atau perbesar kolom nama produk untuk melihat seluruh rincian.")


def receipt_details(api, record):
    receipt_id = record.get("id")
    header = receipt_header(record)
    with st.container(border=True, key="history-detail"):
        st.subheader("Detail transaksi")
        st.markdown(f'<h3 class="history-store-name">{escape(store_label(header))}</h3>', unsafe_allow_html=True)
        st.caption(f"Tanggal struk {transaction_date_label(record)} · Disimpan {saved_date_label(record)}")
        invoice = invoice_number(header)
        if invoice:
            st.caption(f"Nomor struk/invoice {invoice}")
        elif receipt_id is not None:
            st.caption(f"Struk #{receipt_id}")

        with st.container(border=True, key="history-payment"):
            st.metric("Total bayar", rupiah(header.get("total_price")))
            breakdown = [("Subtotal", header.get("subtotal")), ("Pajak", header.get("tax_price")),
                         ("Diskon total", header.get("discount"))]
            st.markdown('<dl class="history-payment-breakdown">' + "".join(
                f"<div><dt>{label}</dt><dd>{escape(rupiah(value))}</dd></div>" for label, value in breakdown
            ) + "</dl>", unsafe_allow_html=True)

        product_details(record)

        if receipt_id is None:
            return
        st.divider()
        if st.session_state.get("delete_receipt_id") == receipt_id:
            st.warning("Hapus struk ini dari riwayat pengeluaran? Tindakan ini tidak dapat dibatalkan.")
            confirm, cancel = st.columns(2)
            if confirm.button("Ya, hapus struk", key=f"confirm_delete_{receipt_id}", type="primary", use_container_width=True):
                try:
                    with st.spinner("Sedang menghapus struk..."):
                        api.delete(receipt_id)
                except ApiError as exc:
                    show_error(exc)
                else:
                    invalidate_history()
                    st.session_state.pop("delete_receipt_id", None)
                    st.session_state["history_notice"] = "Struk berhasil dihapus."
                    st.rerun()
            if cancel.button("Batal", key=f"cancel_delete_{receipt_id}", use_container_width=True):
                st.session_state.pop("delete_receipt_id", None)
                st.rerun()
        elif st.button("Hapus struk", key=f"delete_receipt_{receipt_id}"):
            st.session_state["delete_receipt_id"] = receipt_id
            st.rerun()


def change_page(step):
    st.session_state["history_page"] = st.session_state.get("history_page", 0) + step
    st.session_state.pop("delete_receipt_id", None)


def reset_page():
    st.session_state["history_page"] = 0
    st.session_state.pop("history_selected_receipt", None)
    st.session_state.pop("delete_receipt_id", None)


def reset_filters():
    st.session_state.update(history_query="", history_dates=(), history_sort=SORT_OPTIONS[0])
    reset_page()


def select_receipt(key):
    st.session_state["history_selected_receipt"] = key
    st.session_state.pop("delete_receipt_id", None)


def receipt_list(records, page, total):
    options = [f"id_{record['id']}" if record.get("id") is not None else f"row_{page}_{index}"
               for index, record in enumerate(records)]
    if st.session_state.get("history_selected_receipt") not in options:
        select_receipt(options[0])
    selected = st.session_state["history_selected_receipt"]
    with st.container(border=True, key="history-list"):
        st.subheader("Daftar struk")
        st.caption(f"Menampilkan {page * PAGE_SIZE + 1}–{page * PAGE_SIZE + len(records)} dari {total} struk.")
        for key, record in zip(options, records):
            header = receipt_header(record)
            active = key == selected
            style = "selected" if active else "idle"
            with st.container(border=True, key=f"history-entry-{style}-{key}"):
                st.button(store_label(header), key=f"history_select_{key}", icon=":material/receipt_long:",
                          type="primary" if active else "secondary", use_container_width=True,
                          on_click=select_receipt, args=(key,))
                extra = f"{len(receipt_items(record))} baris produk"
                invoice = invoice_number(header)
                if invoice:
                    extra += f" · {invoice}"
                elif record.get("id") is not None:
                    extra += f" · Struk #{record['id']}"
                st.markdown(f'<div class="history-entry-content"><div class="history-entry-meta">'
                            f'<span>{escape(transaction_date_label(record))}</span>'
                            f'<strong>{escape(rupiah(header.get("total_price")))}</strong></div>'
                            f'<div class="history-entry-extra">{escape(extra)}</div></div>', unsafe_allow_html=True)
        pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        if pages > 1:
            previous, next_page = st.columns(2)
            previous.button("Sebelumnya", disabled=page == 0, on_click=change_page, args=(-1,), use_container_width=True)
            next_page.button("Berikutnya", disabled=page + 1 == pages, on_click=change_page, args=(1,), use_container_width=True)
            st.caption(f"Halaman {page + 1} dari {pages}")
        st.markdown("[Lihat detail struk terpilih](#detail-transaksi)")
    return records[options.index(selected)]


def render(api):
    page_heading("Riwayat struk", "Lihat transaksi yang sudah Anda simpan dan temukan kembali rincian pembeliannya.")
    notice = st.session_state.pop("history_notice", None)
    with st.container(key="history-feedback"):
        if notice:
            st.success(notice)

    with st.container(border=True, key="history-filters"):
        search_col, reset_col, refresh_col = st.columns([3, 1, 1], vertical_alignment="bottom")
        with search_col:
            query = st.text_input("Cari struk", placeholder="Nama toko, produk, nomor invoice, tanggal, atau nominal",
                                  key="history_query", on_change=reset_page)
        reset_col.button("Bersihkan filter", key="reset_history_filters", on_click=reset_filters, use_container_width=True)
        refresh = refresh_col.button("Muat ulang", key="refresh_receipt_history", use_container_width=True)
        try:
            with st.spinner("Memuat riwayat struk..."):
                cached = load_history(api, refresh=refresh)
        except ApiError as exc:
            show_error(exc)
            cached = history_cache()
            if not cached:
                return
            st.warning("Menampilkan riwayat terakhir yang tersedia.")

        records = cached["records"]
        known_dates = [value for record in records if (value := transaction_date(record)) is not None]
        with st.expander("Filter tanggal dan urutan"):
            dates_col, order_col = st.columns(2)
            dates = dates_col.date_input("Periode tanggal struk", value=(),
                                        min_value=min([date(1900, 1, 1), *known_dates]),
                                        max_value=max([date(2100, 12, 31), *known_dates]), format="DD/MM/YYYY",
                                        key="history_dates", on_change=reset_page,
                                        help="Pilih tanggal awal dan akhir. Satu tanggal menampilkan transaksi pada hari tersebut.")
            order = order_col.selectbox("Urutkan", SORT_OPTIONS, key="history_sort", on_change=reset_page)
        active_filters = []
        if dates:
            active_filters.append(f"Periode {dates[0]:%d/%m/%Y} – {dates[-1]:%d/%m/%Y}")
        if order != SORT_OPTIONS[0]:
            active_filters.append(order)
        if active_filters:
            st.caption(" · ".join(active_filters))
        st.caption(f"Terakhir diperbarui pukul {cached['display_time']}.")

    filtered = sort_receipts(filter_receipts(records, query, dates), order)
    amounts = [amount_value(receipt_header(record).get("total_price")) for record in filtered]
    has_filter = bool(query.strip() or dates)
    count_col, total_col = st.columns(2)
    with count_col:
        with st.container(border=True, key="history-count"):
            st.metric("Struk ditemukan" if has_filter else "Struk tersimpan", len(filtered))
            if has_filter:
                st.caption(f"Dari {len(records)} struk tersimpan")
    with total_col:
        with st.container(border=True, key="history-total"):
            st.metric("Total sesuai filter" if has_filter else "Total pengeluaran tercatat",
                      rupiah(sum(value for value in amounts if value is not None)))
    if any(value is None for value in amounts):
        st.caption("Total mencakup struk dengan nominal yang dapat dibaca.")
    if not records:
        st.info("Belum ada struk tersimpan. Gunakan menu Pindai struk untuk menambahkan transaksi pertama.")
        return

    if not filtered:
        st.info("Tidak ditemukan struk yang cocok. Ubah kata kunci atau gunakan Bersihkan filter.")
        return

    pages = (len(filtered) - 1) // PAGE_SIZE + 1
    page = max(0, min(st.session_state.get("history_page", 0), pages - 1))
    st.session_state["history_page"] = page
    visible = filtered[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]
    listing, detail = st.columns([1, 1.75], gap="medium")
    with listing:
        selected = receipt_list(visible, page, len(filtered))
    with detail:
        receipt_details(api, selected)
