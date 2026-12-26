# AI-Powered Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from PDF
documents using an LLM. Built with **Python, LangChain, FAISS, and Streamlit**.

## Features

- 📄 Upload one or more PDF documents
- ✂️ Automatic text extraction and chunking (`RecursiveCharacterTextSplitter`)
- 🧠 Local, free embeddings via `sentence-transformers/all-MiniLM-L6-v2` (no API key needed for embeddings)
- 🔍 Semantic search over document chunks using **FAISS**
- 🤖 Choice of LLM backend: **OpenAI** (GPT-4o / GPT-4o-mini / GPT-3.5) or **Anthropic (Claude)**
- 💬 Interactive chat interface with conversation history
- 📚 Source citations for every answer (shows which chunk/page it came from)

## How It Works (RAG Pipeline)

1. **Load** — PDFs are parsed page-by-page with `PyPDFLoader`.
2. **Split** — Text is split into overlapping chunks (~1000 chars, 150 overlap) to preserve context across boundaries.
3. **Embed** — Each chunk is converted into a vector using a local sentence-transformer model.
4. **Store** — Vectors are indexed in a **FAISS** vector store for fast similarity search.
5. **Retrieve** — On each question, the top-k most relevant chunks are retrieved.
6. **Generate** — The retrieved chunks + question are passed to the LLM via a prompt template, which generates a grounded answer.

## Setup

### 1. Clone / download this folder

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### 5. Get an API key
- **OpenAI**: https://platform.openai.com/api-keys
- **Anthropic**: https://console.anthropic.com/settings/keys

You'll paste this into the sidebar at runtime — it's never stored or logged.

## Usage

1. Open the app in your browser.
2. In the sidebar, choose your LLM provider, model, and paste your API key.
3. Upload one or more PDF files.
4. Click **Process Documents** — this builds the FAISS index.
5. Ask questions in the chat box at the bottom.
6. Expand **📚 Sources** under any answer to see which document/page it came from.

## Project Structure

```
doc-qa-chatbot/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Notes & Possible Extensions

- Embeddings run **locally** (no API cost), so only Q&A generation calls the LLM API.
- To persist the FAISS index across sessions, add `vectorstore.save_local()` /
  `FAISS.load_local()` calls.
- To support more file types (docx, txt, csv), add corresponding LangChain loaders.
- To reduce hallucination further, tune `chunk_size`, `k`, and the prompt template.
- For production use, consider adding authentication and rate limiting around the API key input.

## Resume-Ready Summary

> **AI-Powered Document Q&A Chatbot** — Built a Retrieval-Augmented Generation (RAG)
> chatbot capable of answering questions from PDF documents using an LLM. Integrated
> LangChain and FAISS for efficient document embedding, retrieval, and semantic search.
> Designed an interactive Streamlit interface for real-time user query handling.
> *Technologies: Python, LLM, RAG, LangChain, Streamlit, FAISS*
