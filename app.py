from pathlib import Path

import streamlit as st

from ui.common import get_api


st.set_page_config(
    page_title="Invoice & Receipt AI",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

styles = (Path(__file__).resolve().parent / "ui/styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{styles}</style>", unsafe_allow_html=True)

PAGES = {
    "Pindai struk": ":material/document_scanner:",
    "Tanya pengeluaran": ":material/chat_bubble:",
    "Riwayat struk": ":material/history:",
}
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = next(iter(PAGES))


def show_brand():
    st.markdown(
        '<div class="app-brand"><span class="brand-mark" aria-hidden="true">IR</span>'
        '<div><strong>Invoice &amp; Receipt AI</strong><small>Ekstraksi struk dan invoice</small></div></div>',
        unsafe_allow_html=True,
    )


def switch_page(destination):
    st.session_state["selected_page"] = destination
    st.session_state["navigation_selected"] = True


@st.dialog("Menu utama")
def navigation_drawer():
    if st.session_state.pop("navigation_selected", False):
        st.rerun()
    with st.container(key="navigation-drawer"):
        show_brand()
        for index, (destination, icon) in enumerate(PAGES.items()):
            st.button(destination, key=f"nav_page_{index}", use_container_width=True,
                      icon=icon,
                      type="primary" if destination == st.session_state["selected_page"] else "secondary",
                      on_click=switch_page, args=(destination,))


# Jika callback sudah memicu rerun halaman penuh, panel tidak perlu dibuka lagi.
st.session_state.pop("navigation_selected", None)
page = st.session_state["selected_page"]

with st.container(key="navigation-trigger"):
    if st.button("Menu", icon=":material/menu:", key="open_navigation", use_container_width=True):
        navigation_drawer()

api = get_api()
if page == "Pindai struk":
    from ui.scan import render
elif page == "Tanya pengeluaran":
    from ui.chat import render
else:
    from ui.history import render

render(api)
