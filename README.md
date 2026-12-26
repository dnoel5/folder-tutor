# folder-tutor

A local Retrieval-Augmented Generation (RAG) study tutor. Point it at any folder of course notes (PDF, DOCX, TXT/MD), and it chunks, embeds, indexes them in ChromaDB, and runs an interactive Socratic Q&A and quizzing session in your terminal — 100% locally via Ollama.

> The default system prompt is tuned for exam-style nursing/NCLEX clinical judgment practice, and can be easily customized directly in `folder_tutor.py` for any subject.

## Features

- **Fully local RAG pipeline**: No external API keys or cloud uploads; embeddings and chat run against Ollama
- **Multi-format document ingestion**: Parses PDFs (`pypdf`), Word docs (`python-docx`), and plain text/Markdown files
- **Change-aware persistent indexing**: Stores the ChromaDB index locally (keyed by folder path hash) and skips re-embedding when the folder hasn't changed
- **Network-mount safe**: Defaults index storage to `~/.folder_tutor_indexes/` instead of inside the study folder so SQLite/HNSW indexes don't hit readonly/locking errors on CIFS/SMB shares
- **Rich terminal UI**: Formatted Markdown answers via `rich` with plain-text fallback

## Quickstart

```bash
git clone https://github.com/dnoel5/folder-tutor.git
cd folder-tutor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Make sure Ollama is running and pull the default chat and embedding models:

```bash
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

### Usage

```bash
# Start tutoring on a folder of course materials
python folder_tutor.py ./notes

# Custom models, retrieval count, or forced re-index
python folder_tutor.py ./notes --model llama3.1:8b --embed-model nomic-embed-text --k 8 --rebuild

# Point to a remote Ollama host on your network
OLLAMA_HOST=http://my-ollama-box:11434 python folder_tutor.py ./notes
```

Inside the session, ask questions directly, type `quiz me on <topic>`, or enter `exit` to quit.

## Architecture

```text
Study Folder (PDF / DOCX / TXT / MD)
   │
   ▼  Chunking (1200 chars, 200 overlap)
Ollama Embeddings (nomic-embed-text)
   │
   ▼  Persistent vector index (ChromaDB in ~/.folder_tutor_indexes/)
Top-k Semantic Retrieval (k=6 default)
   │
   ▼  Grounded prompt + retrieved context
Ollama Chat Model (qwen2.5:14b) ──► Rich Markdown terminal output
```

## Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_HOST` | Ollama API base URL | `http://localhost:11434` |

## License

MIT — see [LICENSE](LICENSE).
