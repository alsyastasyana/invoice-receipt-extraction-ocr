"""Tanya jawab pengeluaran dengan percakapan dan status API yang persisten."""

import streamlit as st

from ui.api import ApiError
from ui.common import page_heading, show_error

EXAMPLES = (
    "Berapa total pengeluaran saya bulan ini?",
    "Berapa pengeluaran saya untuk makanan?",
    "Apa produk termahal yang pernah saya beli?",
)


def chat_state():
    if "receipt_chat" not in st.session_state:
        st.session_state["receipt_chat"] = {"messages": [], "error": None, "failed_question": None}
    return st.session_state["receipt_chat"]


def start_new_chat():
    st.session_state.pop("receipt_chat", None)


def ask_question(api, state, question, *, retry=False):
    if not retry:
        state["messages"].append({"role": "user", "content": question})
    state.update(error=None, failed_question=None)
    try:
        with st.chat_message("assistant"):
            with st.spinner("Sedang mencari jawaban dari riwayat struk..."):
                payload = api.ask(question)
    except ApiError as exc:
        state.update(error=exc, failed_question=question)
    else:
        state["messages"].append({"role": "assistant", "content": payload["answer"], "details": payload})
    st.rerun()


def render(api):
    state = chat_state()
    page_heading("Tanya pengeluaran", "Ajukan pertanyaan tentang transaksi dan barang yang sudah Anda simpan.")
    if state["messages"]:
        st.button("Mulai percakapan baru", on_click=start_new_chat, key="new_expense_chat")

    suggestion = None
    if not state["messages"]:
        with st.container(border=True, key="chat-examples"):
            st.subheader("Apa yang ingin Anda ketahui?")
            st.caption("Anda bisa memilih contoh pertanyaan atau menulis pertanyaan sendiri.")
            for index, example in enumerate(EXAMPLES):
                if st.button(example, key=f"chat_example_{index}", use_container_width=True):
                    suggestion = example

    for message in state["messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.markdown(message["content"])
            else:
                st.write(message["content"])

    retry = False
    if state["error"]:
        show_error(state["error"])
        retry = st.button("Coba pertanyaan lagi", key="retry_expense_question")
    prompt = st.chat_input("Tulis pertanyaan tentang pengeluaran Anda...")
    if prompt and prompt.strip():
        with st.chat_message("user"):
            st.write(prompt)
        ask_question(api, state, prompt.strip())
    elif suggestion:
        with st.chat_message("user"):
            st.write(suggestion)
        ask_question(api, state, suggestion)
    elif retry and state["failed_question"]:
        ask_question(api, state, state["failed_question"], retry=True)
