"""Komponen kecil dan state yang dipakai bersama oleh halaman."""

from datetime import datetime
from time import monotonic

import streamlit as st

from pipeline.amounts import amount_or_zero
from ui.api import ReceiptAPI

HISTORY_TTL = 30
CATEGORIES = ["Makanan", "Minuman", "Kebutuhan Rumah", "Perawatan Diri", "Lainnya"]


def get_api():
    if "receipt_api" not in st.session_state:
        st.session_state["receipt_api"] = ReceiptAPI()
    return st.session_state["receipt_api"]


def show_error(error):
    st.error(str(error))
    if error.detail:
        with st.expander("Detail teknis (opsional)"):
            st.text(error.detail[:2000])


def page_heading(title, description):
    st.title(title)
    st.write(description)


def amount_value(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return amount_or_zero(value, strict=True)
    except (ValueError, TypeError, ArithmeticError):
        return None


def rupiah(value):
    amount = amount_value(value)
    if amount is None:
        return "—"
    decimals = 0 if amount.is_integer() else 2
    number = f"{abs(amount):,.{decimals}f}".translate(str.maketrans(",.", ".,"))
    return f"{'-' if amount < 0 else ''}Rp{number}"


def display_date(value):
    if not value or str(value).strip().lower() in ("unknown", "none", "-", ""):
        return "Belum diketahui"
    try:
        date = datetime.fromisoformat(str(value))
        return date.strftime("%d/%m/%Y")
    except ValueError:
        return str(value)


def invalidate_history():
    st.session_state.pop("receipt_history_cache", None)


def history_cache():
    return st.session_state.get("receipt_history_cache")


def load_history(api, *, refresh=False):
    cached = history_cache()
    if not refresh and cached and monotonic() - cached["fetched_at"] < HISTORY_TTL:
        return cached
    records = api.receipts()
    cached = {"records": records, "fetched_at": monotonic(), "display_time": datetime.now().strftime("%H:%M:%S")}
    st.session_state["receipt_history_cache"] = cached
    return cached
