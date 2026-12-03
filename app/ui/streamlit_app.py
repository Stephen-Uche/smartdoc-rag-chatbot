import streamlit as st

st.set_page_config(
    page_title="SmartDoc RAG",
    page_icon="📚",
    layout="wide",
)

if "chat_activity" not in st.session_state:
    st.session_state.chat_activity = []

chat_page = st.Page(
    "app_pages/chat.py",
    title="Chat",
    icon=":material/chat:",
    default=True,
    help="Upload documents, index them, and ask grounded questions.",
)

evaluation_page = st.Page(
    "app_pages/evaluation.py",
    title="Evaluation",
    icon=":material/analytics:",
    help=(
        "Review answer accuracy, retrieval quality, response time, "
        "and automated test results."
    ),
)

selected_page = st.navigation(
    [chat_page, evaluation_page],
    position="sidebar",
)

selected_page.run()
