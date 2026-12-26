"""
AI-Powered Document Q&A Chatbot
--------------------------------
A Retrieval-Augmented Generation (RAG) chatbot that answers questions
from uploaded PDF documents using LangChain, FAISS, and an LLM.

Run with:  streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------
st.set_page_config(page_title="Document Q&A Chatbot", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (question, answer, sources)
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

PROMPT_TEMPLATE = """You are a helpful assistant answering questions strictly based on the
provided document context. If the answer is not contained in the context, say
"I couldn't find that in the document" instead of making something up.

Context:
{context}

Question: {question}

Answer clearly and concisely, citing the relevant part of the document where useful.
"""


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Local, free embeddings model (no API key required)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_and_split_pdfs(uploaded_files, chunk_size=1000, chunk_overlap=150):
    """Load PDFs, extract text, and split into overlapping chunks."""
    all_docs = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = uploaded_file.name
        all_docs.extend(docs)
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(all_docs)


def build_vectorstore(chunks):
    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def get_llm(provider, api_key, model_name, temperature):
    """Instantiate the chosen LLM via LangChain."""
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(api_key=api_key, model=model_name, temperature=temperature)
    elif provider == "Anthropic (Claude)":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(api_key=api_key, model=model_name, temperature=temperature)
    else:
        raise ValueError("Unsupported provider")


def answer_question(vectorstore, llm, question, k=4):
    """Retrieve relevant chunks, build the prompt, and call the LLM directly.
    This avoids depending on the (now deprecated) langchain.chains.RetrievalQA."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    source_docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in source_docs)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)

    return answer, source_docs


# ---------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    provider = st.selectbox("LLM Provider", ["OpenAI", "Anthropic (Claude)"])

    default_models = {
        "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        "Anthropic (Claude)": ["claude-sonnet-4-6", "claude-haiku-4-5-20251001"],
    }
    model_name = st.selectbox("Model", default_models[provider])

    api_key = st.text_input(f"{provider} API Key", type="password")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
    top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)

    st.divider()
    st.header("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
    )

    process_btn = st.button("Process Documents", use_container_width=True)

    if process_btn:
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Reading, chunking, and embedding documents..."):
                chunks = load_and_split_pdfs(uploaded_files)
                st.session_state.vectorstore = build_vectorstore(chunks)
                st.session_state.processed_files = [f.name for f in uploaded_files]
            st.success(f"Processed {len(uploaded_files)} document(s) into {len(chunks)} chunks.")

    if st.session_state.processed_files:
        st.caption("Indexed files:")
        for f in st.session_state.processed_files:
            st.caption(f"• {f}")

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ---------------------------------------------------------------------
# Main area — chat
# ---------------------------------------------------------------------
st.title("📄 AI-Powered Document Q&A Chatbot")
st.caption("Ask questions about your uploaded PDFs. Powered by RAG (LangChain + FAISS).")

if st.session_state.vectorstore is None:
    st.info("👈 Upload a PDF and click **Process Documents** in the sidebar to get started.")

# Render existing chat history
for question, answer, sources in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("📚 Sources"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f"**Source {i}** — {src.metadata.get('source', 'unknown')} "
                                f"(page {src.metadata.get('page', '?')})")
                    st.caption(src.page_content[:400] + "...")

# Chat input
user_question = st.chat_input("Ask a question about your document(s)...")

if user_question:
    if st.session_state.vectorstore is None:
        st.error("Please upload and process a document first.")
    elif not api_key:
        st.error(f"Please enter your {provider} API key in the sidebar.")
    else:
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_llm(provider, api_key, model_name, temperature)
                    answer, sources = answer_question(
                        st.session_state.vectorstore, llm, user_question, k=top_k
                    )

                    st.markdown(answer)
                    if sources:
                        with st.expander("📚 Sources"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Source {i}** — {src.metadata.get('source', 'unknown')} "
                                            f"(page {src.metadata.get('page', '?')})")
                                st.caption(src.page_content[:400] + "...")

                    st.session_state.chat_history.append((user_question, answer, sources))
                except Exception as e:
                    st.error(f"Error generating answer: {e}")