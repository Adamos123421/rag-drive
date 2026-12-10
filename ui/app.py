"""Chat UI. Talks to the API only.

    streamlit run ui/app.py

Each visitor gets a private space whose key is in the page address (?space=...):
the PDFs they upload can only be seen and searched from that link.
"""

import os
import re
import secrets

import requests
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")
SPACE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")

st.set_page_config(page_title="Ask your PDFs", page_icon="📄", layout="wide")


def api(method: str, path: str, **kwargs):
    response = requests.request(method, f"{API_URL}{path}", timeout=300, **kwargs)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise RuntimeError(detail)
    return response.json()


def show_sources(sources: list[dict]) -> None:
    for source in sources:
        title = f"[{source['number']}] {source['document_name']} · {source['pages']}"
        with st.expander(title):
            for quote in source["quotes"]:
                st.markdown(f"> {quote}")
            if source.get("link"):
                st.markdown(f"[Open in Google Drive]({source['link']})")
            st.caption("Full passage given to the model")
            st.text(source["excerpt"])


def current_space() -> str:
    """The visitor's space key, from the address; a new random one on the first visit."""
    space = st.query_params.get("space", "")
    if not SPACE_RE.match(space):
        space = secrets.token_urlsafe(16)
        st.query_params["space"] = space
    return space


space = current_space()
if st.session_state.get("space") != space:
    st.session_state.space = space
    st.session_state.history = []


def load_documents() -> list[dict]:
    return api("GET", "/documents", params={"workspace": space})


# --- sidebar: the visitor's documents -------------------------------------------

with st.sidebar:
    try:
        health = api("GET", "/health")
        documents = load_documents()
    except Exception as exc:
        st.error(f"API not reachable at {API_URL}\n\n{exc}")
        st.stop()
    limits = health.get("limits", {})

    st.header("My documents")
    st.caption(
        "🔒 Private: only this page's address can see them. Bookmark it to come back. "
        f"Deleted after {limits.get('upload_ttl_hours', 24)} h."
    )

    with st.form("upload", clear_on_submit=True, border=False):
        uploaded = st.file_uploader(
            f"Add a PDF (max {limits.get('max_upload_mb', 20)} MB, "
            f"{limits.get('max_upload_pages', 100)} pages)",
            type=["pdf"],
        )
        submitted = st.form_submit_button("Upload and index", width="stretch")
    if submitted and uploaded is not None:
        with st.spinner(f"Reading and indexing {uploaded.name}..."):
            try:
                result = api(
                    "POST",
                    "/upload",
                    data={"workspace": space},
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                )
                st.success(
                    f"{result['name']}: {result['n_pages']} pages, {result['n_chunks']} chunks"
                )
                documents = load_documents()
            except Exception as exc:
                st.error(str(exc))

    mine = [d for d in documents if d["mine"]]
    shared = [d for d in documents if not d["mine"]]
    for doc in mine:
        name_col, delete_col = st.columns([5, 1], vertical_alignment="center")
        name_col.markdown(f"📄 **{doc['name']}**")
        name_col.caption(f"{doc['n_pages']} pages · {doc['n_chunks']} chunks")
        if delete_col.button("🗑️", key=f"delete-{doc['id']}", help="Delete this document"):
            try:
                api("DELETE", f"/documents/{doc['id']}", params={"workspace": space})
            except Exception as exc:
                st.error(str(exc))
            st.rerun()
    if not mine:
        st.info(
            f"No document yet. Add up to {limits.get('max_documents_per_space', 5)} PDFs above."
        )

    if shared:
        st.header("Example documents")
        st.caption("Shared with everyone, from the Google Drive folder.")
        icons = {"ready": "✅", "empty": "⚠️", "failed": "❌"}
        for doc in shared:
            st.markdown(f"{icons.get(doc['status'], '•')} **{doc['name']}**")
            st.caption(f"{doc['n_pages']} pages · {doc['n_chunks']} chunks")

    ready = {d["id"]: d for d in documents if d["status"] == "ready"}

    def label(doc_id):
        if doc_id is None:
            return "All documents"
        doc = ready[doc_id]
        return doc["name"] if doc["mine"] else f"{doc['name']} (example)"

    scope = st.selectbox("Ask about", [None, *ready], format_func=label)
    st.caption(f"Model: {health.get('model')} via {health.get('llm_backend')}")

# --- chat ------------------------------------------------------------------------

st.title("Ask your PDFs")
st.caption(
    "Upload a PDF on the left, then ask questions: answers cite the pages they come from. "
    "The text of your PDFs is sent to OpenAI to answer, so don't upload confidential documents."
)

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            show_sources(turn["sources"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the PDFs and asking the model..."):
            try:
                result = api(
                    "POST",
                    "/ask",
                    json={
                        "question": question,
                        "workspace": space,
                        "document_ids": [scope] if scope else None,
                    },
                )
                content, sources = result["answer"], result["sources"]
            except Exception as exc:
                content, sources = f"**Error:** {exc}", []
        st.markdown(content)
        show_sources(sources)
    st.session_state.history.append({"role": "assistant", "content": content, "sources": sources})
