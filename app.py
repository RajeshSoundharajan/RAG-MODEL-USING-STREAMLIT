
from __future__ import annotations

import hashlib
import streamlit as st

from rag import answer_question, build_index, get_client, load_notes


# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="StudyBuddy | AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 StudyBuddy")
st.caption("Your notes-grounded AI study assistant")

st.info(
    "AI-generated answers may be incorrect. "
    "Answers are grounded in the notes currently loaded; "
    "verify important information with your course material."
)


# -------------------------------
# SESSION STATE
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_notes" not in st.session_state:
    st.session_state.uploaded_notes = {}

if "index" not in st.session_state:
    st.session_state.index = []

if "index_signature" not in st.session_state:
    st.session_state.index_signature = ""

if "client" not in st.session_state:
    st.session_state.client = None


# -------------------------------
# SIDEBAR - NOTES UPLOAD
# -------------------------------

with st.sidebar:

    st.header("🗂️ Your study notes")

    uploads = st.file_uploader(
        "Upload one or more .txt files",
        type=["txt"],
        accept_multiple_files=True
    )

    if uploads:
        for file in uploads:
            content = file.getvalue().decode(
                "utf-8",
                errors="replace"
            ).strip()

            if content:
                st.session_state.uploaded_notes[
                    file.name
                ] = content

        st.success(
            f"Loaded {len(uploads)} file(s) into this session."
        )

    st.markdown("**Notes available**")

    base_docs = load_notes("notes")

    all_docs = list(base_docs) + [
        {
            "source": name,
            "text": content
        }
        for name, content
        in st.session_state.uploaded_notes.items()
        if name not in {
            doc["source"] for doc in base_docs
        }
    ]

    if all_docs:
        for doc in all_docs:
            st.write(f"📄 {doc['source']}")
    else:
        st.caption(
            "No notes loaded yet. Upload a .txt file to begin."
        )

    # Generate signature for detecting note changes

    signature_payload = "\n".join(
        f"{d['source']}:{hashlib.sha256(d['text'].encode()).hexdigest()}"
        for d in all_docs
    )

    signature = hashlib.sha256(
        signature_payload.encode()
    ).hexdigest()

    if st.button(
        "🔄 Process / refresh notes",
        use_container_width=True,
        disabled=not all_docs
    ):

        try:
            with st.spinner(
                "Chunking notes and preparing embeddings..."
            ):

                st.session_state.client = (
                    st.session_state.client or get_client()
                )

                st.session_state.index = build_index(
                    all_docs,
                    client=st.session_state.client
                )

                st.session_state.index_signature = signature

            st.success(
                f"Ready! Indexed {len(st.session_state.index)} chunks."
            )

        except Exception as exc:
            st.error(f"Could not process notes: {exc}")

    if all_docs and signature != st.session_state.index_signature:
        st.warning(
            "Notes changed. Click **Process / refresh notes** "
            "to make new content searchable."
        )

    st.divider()

    if st.button(
        "Clear chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Tip: Ask for a definition, summary, explanation, "
        "or quiz based on your notes."
    )


# -------------------------------
# DISPLAY CHAT HISTORY
# -------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("Sources used"):

                for source in message["sources"]:

                    st.caption(
                        f"{source['source']} · "
                        f"similarity {source['score']:.2f}"
                    )


# -------------------------------
# CHAT INPUT
# -------------------------------

question = st.chat_input(
    "Ask a question about your notes..."
)


# -------------------------------
# PROCESS USER QUESTION
# -------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            if not st.session_state.index:

                answer = (
                    "Please upload or add notes, then click "
                    "**Process / refresh notes** in the sidebar."
                )

                sources = []

            else:

                st.session_state.client = (
                    st.session_state.client or get_client()
                )

                with st.spinner("Thinking from your notes..."):

                    answer, matches = answer_question(
                        question,
                        st.session_state.index,
                        client=st.session_state.client
                    )

                sources = [
                    {
                        "source": item["source"],
                        "score": item["score"]
                    }
                    for item in matches
                    if item.get("score", 0) >= 0.20
                ]

            st.markdown(answer)

            if sources:

                with st.expander("Sources used"):

                    for source in sources:

                        st.caption(
                            f"{source['source']} · "
                            f"similarity {source['score']:.2f}"
                        )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as exc:

            error = f"Something went wrong: {exc}"

            st.error(error)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error,
                "sources": []
            })
