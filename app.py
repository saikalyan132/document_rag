import streamlit as st
from src.rag_pipeline import build_knowledge_base, answer_question

st.title("Intelligent Document Q/A")

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)

if not files:
    st.session_state.clear()
    st.info("Upload at least one PDF to begin.")
    st.stop()

file_ids = [file.file_id for file in files]

if st.session_state.get("file_ids") != file_ids:
    st.session_state.clear()
    try:
        with st.spinner("Reading and indexing..."):
            for file in files:
                file.seek(0)
            st.session_state.knowledge = build_knowledge_base(files)
            st.session_state.file_ids = file_ids
            st.session_state.history = []
    except ValueError as error:
        st.error(str(error))
        st.stop()

index, chunks = st.session_state.knowledge
question = st.chat_input("Ask about your documents")

if question:
    try:
        with st.spinner("Thinking..."):
            answer, sources = answer_question(index, chunks, question, top_k)
        st.session_state.history.append((question, answer, sources))
    except Exception as error:
        st.error(f"Could not get an answer: {error}")

for asked, answer, sources in st.session_state.history:
    st.chat_message("user").write(asked)
    with st.chat_message("assistant"):
        st.write(answer)
        for number, source in enumerate(sources, start=1):
            label = f"Source {number}: {source['source']}, page {source['page']}"
            with st.expander(label):
                st.text(source["text"])
                