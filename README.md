# RAG-GPT

A Gradio chatbot that answers questions about your PDF documents using retrieval-augmented generation (RAG). Documents are stored in Cloudflare R2, embedded with Google Gemini, indexed in Chroma, and answered by a model served through OpenRouter.

**[Try the live demo](https://huggingface.co/spaces/nekytasnim/RAG-GPT)**

![RAG-GPT answering a question with references](images/demo.png)

## Features

- **Chat with preprocessed documents:** query a persistent Chroma index built from PDFs in R2.
- **Chat with uploaded documents:** build a temporary, in-memory index from your own PDFs.
- **Summarize a PDF:** summarize each page, then combine the results into a final summary.
- **References panel:** view the retrieved passages, page numbers and temporary (1-hour) PDF links.
- **Response controls:** choose Detailed or Concise answers and set the temperature.

## How it works

1. PDFs are loaded from R2 and split into overlapping chunks (1500 characters, 500 overlap).
2. Chunks are embedded with `gemini-embedding-001` and stored in Chroma.
3. For each question, the 3 most similar chunks are retrieved.
4. The chunks, recent chat history (2 exchanges) and question are sent to the model.

## Requirements

- Python 3.13 or newer (based on the pinned dependencies)
- A [Google Gemini API key](https://aistudio.google.com/) for embeddings
- An [OpenRouter API key](https://openrouter.ai/) for chat and summaries
- A Cloudflare R2 bucket with S3 API credentials

## Setup

```bash
git clone https://github.com/nekytasnim/RAG-GPT.git
cd RAG-GPT
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_key
OPENROUTER_API_KEY=your_openrouter_key
CLOUDFLARE_R2_ACCOUNT_ID=your_account_id
CLOUDFLARE_R2_ACCESS_KEY_ID=your_access_key_id
CLOUDFLARE_R2_SECRET_ACCESS_KEY=your_secret_access_key
```

Set your bucket name in `configs/app_config.yml`. The default is `rag-gpt-documents`.

## Usage

Run all commands from the project root.

### 1. Build the vector database

Upload your PDFs to the `pre-processed/` prefix in your R2 bucket, then run:

```bash
python src/build_processed_vectordb.py
```

The repository already includes a database in `data/vectordb/processed/chroma`, and the script skips building if one exists. **To index your own documents, delete that folder first.**

### 2. Start the app

```bash
python src/raggpt_app.py
```

Open the local URL printed in the terminal (usually http://127.0.0.1:7860).

### 3. Choose a mode under "RAG with"

| Mode | What to do |
|---|---|
| Preprocessed doc | Ask a question about the indexed documents |
| Upload doc: Process for RAG | Select this mode, upload PDFs, then ask questions |
| Upload doc: Give full summary | Select this mode, then upload a PDF |

Select the mode **before** uploading. Uploaded files are saved to the `uploaded/` prefix in your R2 bucket and are not removed automatically.

## Configuration

Settings are in `configs/app_config.yml`.

| Setting | Default | Purpose |
|---|---|---|
| `llm_config.engine` | `openrouter/free` | Chat and summary model |
| `embedding_model_config.engine` | `gemini-embedding-001` | Embedding model |
| `splitter_config.chunk_size` / `chunk_overlap` | 1500 / 500 | Text chunking |
| `retrieval_config.k` | 3 | Chunks retrieved per question |
| `memory.number_of_q_a_pairs` | 2 | Chat history included |

`openrouter/free` can route requests to different free models, so answer quality may vary. If you change the embedding model, rebuild the database.

## Project structure

```
configs/app_config.yml          App settings
src/raggpt_app.py               Gradio interface (entry point)
src/build_processed_vectordb.py Builds the persistent index
src/serve.py                    Cloudflare R2 storage
src/utils/                      Chat, upload, summary and indexing logic
tests/                          Pytest suite
data/vectordb/                  Persisted Chroma database
images/                         Chat avatars
```

## Testing

```bash
pytest
```

The tests use placeholder API keys for OpenRouter and Gemini unless real values are already set.

## Known limitations

- Only PDF files are supported; Word documents are not.
- Summary mode processes only the first uploaded file.
- Scanned PDFs without a text layer are not supported (no OCR).