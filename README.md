# Multi-PDF QA Retriever

Production-ready Retrieval-Augmented Generation (RAG) stack that ingests multiple PDFs, persists embeddings in [ChromaDB](https://www.trychroma.com/), and answers questions using [LangChain](https://www.langchain.com/) and OpenAI models. The project ships with both Typer-based CLI commands and a FastAPI service, making it easy to embed in automation workflows or launch as an API.

**Note**: This system answers questions based ONLY on the content of your ingested PDFs. It does not have access to external knowledge or general AI training data.

```
┌───────────┐     ┌──────────────┐     ┌───────────────┐     ┌────────────┐
│  PDFs in  │ --> │ Document      │ --> │ Text Chunking  │ --> │ OpenAI      │
│  source/  │     │ Loading       │     │ (Recursive)    │     │ Embeddings  │
└───────────┘     └──────────────┘     └───────────────┘     └────┬────────┘
                                                                   │
                                                                   ▼
                                                          ┌─────────────────┐
                                                          │ Chroma Vector DB │
                                                          └──────┬──────────┘
                                                                 │
                 ┌────────────────────────────┐                  │
                 │ Typer CLI / FastAPI Query   │◄────────────────┘
                 └────────────────────────────┘
```

## Features

- Plug-and-play ingestion pipeline for any folder of PDFs.
- Persistent Chroma vector store for reuse across sessions.
- CLI commands for ingestion and querying (`python -m cli`).
- REST API powered by FastAPI with `/ingest` and `/query` endpoints.
- Environment-driven configuration via Pydantic settings.
- Test suite with mocked LLM interactions to avoid external calls.

## Prerequisites

- Python 3.10+
- OpenAI API key with access to chat and embedding models

## Quick Start

1. **Create and activate a virtual environment** (recommended)

   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**

   ```bash
   cp .env.example .env
   # edit .env to add OPENAI_API_KEY and optional overrides
   ```

4. **Ingest documents**

   ```bash
   python -m cli ingest --source-dir data/source
   ```

5. **Ask a question**

   ```bash
   python -m cli ask "What is this paper about?"
   ```

## CLI Usage

```bash
python -m cli [command] [options]
```

- `ingest` – load PDFs, chunk, embed, and persist to Chroma.
  - Options: `--source-dir`, `--persist-dir`, `--refresh`, `-v/--verbose`.
- `ask` – submit a natural language question against the vector store.
  - Options: `--k` (override retrieved chunk count), `--hide-sources` to suppress provenance.

## API Usage

Run the FastAPI app locally:

```bash
uvicorn app.main:app --reload
```

Interact with the endpoints:

- `POST /ingest`

  ```json
  {
    "source_dir": "data/source",
    "persist_dir": "data/chroma",
    "refresh": true
  }
  ```

- `POST /query`

  ```json
  {
    "query": "What is this paper about?",
    "k": 4,
    "with_sources": true
  }
  ```

Refer to the automatically generated API docs at `http://localhost:8000/docs`.

## Configuration

Key settings are controlled via environment variables (see `.env.example`):

- `OPENAI_API_KEY` – required for embeddings and chat completions.
- `DOCS_SOURCE_DIR` – default PDF folder (`./data/source`).
- `CHROMA_PERSIST_DIR` – vector store persistence path (`./data/chroma`).
- `CHUNK_SIZE` / `CHUNK_OVERLAP` – controls chunk granularity.
- `LLM_MODEL` / `EMBEDDING_MODEL` – OpenAI model identifiers.

## Plugging in Custom PDFs

The system is designed for easy "plug-and-play" PDF ingestion. Here are several ways to add your own documents:

### Method 1: Use CLI Source Directory Option (Recommended)

Simply specify your custom PDF directory when ingesting:

```bash
# Replace with your actual directory containing PDFs
python -m cli ingest --source-dir /path/to/your/pdf/folder --refresh

# Example with a specific folder
python -m cli ingest --source-dir ./my_documents --refresh
```

### Method 2: Configure Default Source Directory

Edit your `.env` file to change the default source directory:

```bash
# In your .env file, set:
DOCS_SOURCE_DIR=./my_custom_pdfs

# Then ingest from the default location
python -m cli ingest --refresh
```

### Method 3: Environment Variable Override

Set the environment variable directly:

```bash
# Linux/macOS
export DOCS_SOURCE_DIR=/path/to/your/pdfs
python -m cli ingest --refresh

# Windows PowerShell
$env:DOCS_SOURCE_DIR = "C:\path\to\your\pdfs"
python -m cli ingest --refresh
```

### Step-by-Step Process

1. **Place your PDFs** in any directory (e.g., `my_pdfs/`)

2. **Ingest them** using one of the methods above:
   ```bash
   python -m cli ingest --source-dir my_pdfs --refresh
   ```

3. **Query your documents**:
   ```bash
   python -m cli ask "What does my document say about X?"
   # Or be more specific when you have multiple PDFs:
   python -m cli ask "What are the main findings about dark energy?"
   python -m cli ask "What is the Hubble tension?"
   ```

### Important Notes

- **Use `--refresh`** when switching to new documents to rebuild the vector store
- The system automatically processes **all PDF files** in the specified directory
- PDFs are chunked into smaller pieces for better retrieval (default: 1000 characters with 200 overlap)
- You can keep multiple PDF directories and switch between them using the `--source-dir` option
- The vector store persists separately, so you can query different document sets independently
- **Ask specific questions**: When you have multiple PDFs, be specific in your questions rather than asking "What is this PDF about?" - try "What are the main findings about [topic]?" or "Explain [specific concept]"
- **Document-only answers**: The system answers based ONLY on the content of your ingested PDFs. It will say "I do not know" for questions about concepts or definitions not present in your documents, even if they're common knowledge

### Example Workflow

```bash
# Create a directory for your PDFs
mkdir my_research_papers

# Copy your PDFs there
cp *.pdf my_research_papers/

# Ingest them
python -m cli ingest --source-dir my_research_papers --refresh

# Ask questions
python -m cli ask "What are the key findings about early dark energy?"
```

## Development

Useful commands:

```bash
make install   # install dependencies
make lint      # run Ruff static analysis
make test      # execute pytest suite
make serve     # launch FastAPI with uvicorn
make ingest    # run CLI ingestion (uses python -m cli)
make ask QUESTION="Explain the document"  # query helper
```

## Testing Strategy

Tests rely on lightweight stubs that avoid external API calls:

- `tests/test_splitter.py` validates chunking behaviour.
- `tests/test_ingest_documents.py` asserts ingestion guard rails.
- `tests/test_retriever.py` ensures retrieval responses are normalised.

Run `make test` (or `pytest`) to execute the suite.

## Extending

- Drop new PDFs into `data/source/` and rerun ingestion with `--refresh`.
- Swap out OpenAI models via `.env` without code changes.
- Integrate additional loaders (e.g., `TextLoader`) by extending `src/pipeline/loader.py`.
- Add custom prompts by supplying a new `PromptTemplate` to `build_retrieval_chain`.
- Adjust chunk size and overlap in `.env` for different document types.

