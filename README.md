# doc_marginalia
Marginalia is a document question-answering app built with Streamlit. It finds the most relevant passages in your files using hybrid search and answers your questions with numbered source citations you can verify.

# Marginalia

A Streamlit app for asking questions about your documents. It finds the most relevant passages and gives answers with numbered source citations.

## Features

- Upload PDF, Word, text, Markdown and CSV files
- Hybrid search (meaning and keywords) with optional reranking
- Streaming answers with cited sources
- Works with Groq, OpenAI, Ollama or any OpenAI-compatible provider

## Setup

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Usage

1. Upload files in the sidebar and click **Add to library**.
2. Choose a provider, enter your API key and select a model.
3. Ask questions in the **Ask** tab and check the sources under each answer.

Search works without an API key. A key is only needed for written answers.

## Notes

- Documents and chat history are kept in memory and cleared when the session ends.
- The embedding model downloads on first use, so an internet connection is required.
