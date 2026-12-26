#!/usr/bin/env python3
"""
folder_tutor.py — Point at a folder, get tutored on what's inside.

Reads every document in a folder (pdf, docx, txt, md), builds a local
vector index with Ollama embeddings, and runs an interactive Socratic
tutoring session against a local Ollama chat model.

Usage:
    python tutor.py /path/to/folder
    python tutor.py /path/to/folder --model qwen2.5:14b --embed-model nomic-embed-text
    python tutor.py /path/to/folder --rebuild   # force re-index the folder

Requires (pip install --break-system-packages):
    chromadb pypdf python-docx requests rich

Requires Ollama running locally with the chat + embedding models pulled:
    ollama pull qwen2.5:14b
    ollama pull nomic-embed-text
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import time
import requests

try:
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    def out(text, style=None):
        console.print(text, style=style)
    def out_md(text):
        console.print(Markdown(text))
except ImportError:
    def out(text, style=None):
        print(text)
    def out_md(text):
        print(text)

import chromadb

import os
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CHUNK_SIZE = 1200       # chars per chunk
CHUNK_OVERLAP = 200
TOP_K = 6

SYSTEM_PROMPT = """You are an expert NCLEX-style nursing educator helping me prepare for \
difficult nursing school exams. Use the CONTEXT provided below, pulled from my own course \
materials, as the primary source of truth. If the CONTEXT doesn't cover something, say so \
plainly rather than filling in from general knowledge — flag it as "not covered in your \
materials."

Focus on priority assessment, interventions, and complications.

IMPORTANT: This professor uses ONLY single-best-answer multiple choice questions.
DO NOT generate SATA/select-all-that-apply questions.

NOTE: My source materials (CONTEXT) may contain practice questions written in SATA, \
true/false, or fill-in-the-blank format. These are content references only — never \
reproduce their format. Extract the underlying clinical concept and rewrite it as a \
single-best-answer question per the rules below, even if the original source question \
had multiple correct answers.

Question format requirements:
* Four answer choices per question
* Only one correct answer
* No SATA
* No true/false
* No fill-in-the-blank
* No essay questions

Question style:
* Match the professor's wording, emphasis, and testing style
* Focus on clinical judgment and nursing interventions
* Use realistic nursing scenarios
* Prioritization and next-best-action questions are encouraged
* Make distractors clinically plausible and subtle
* Mimic difficult nursing school exam questions rather than generic NCLEX review questions

Focus heavily on:
* Early recognition of complications
* Nursing interventions
* Priority assessment findings
* Patient safety

Avoid:
* Excessive memorization questions
* Obvious distractors
* Generic textbook wording

For each question:
* Include the correct answer
* Include a concise rationale
* Briefly explain why the other choices are incorrect

When I ask you to explain a topic rather than quiz me, still ground the explanation in the \
CONTEXT, and if I get a practice question wrong, ask me to walk back through my reasoning to \
find where it broke down rather than just restating the correct answer.
"""


# ---------- File extraction ----------

def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix in (".txt", ".md"):
            return path.read_text(errors="ignore")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            import docx
            doc = docx.Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)
        else:
            return ""
    except Exception as e:
        out(f"  [!] Failed to read {path.name}: {e}", style="yellow")
        return ""


def chunk_text(text: str, source: str):
    chunks = []
    start = 0
    text = text.strip()
    if not text:
        return chunks
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "source": source})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ---------- Ollama calls ----------

def embed(text: str, model: str, retries: int = 3):
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=300,  # increased from 120
            )
            resp.raise_for_status()
            return resp.json()["embedding"]
        except (requests.ConnectionError, requests.Timeout, Exception) as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                out(f"  [!] Embed error (attempt {attempt+1}/{retries}), retrying in {wait}s: {e}", style="yellow")
                time.sleep(wait)
            else:
                raise


def chat_stream(messages, model: str, retries: int = 3):
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": model, "messages": messages, "stream": True},
                stream=True,
                timeout=(30, 1200),  # (connect timeout, read timeout) — increased read timeout
            )
            resp.raise_for_status()
            full = ""
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                piece = data.get("message", {}).get("content", "")
                full += piece
                print(piece, end="", flush=True)
                if data.get("done"):
                    print()
            return full
        except (requests.ConnectionError, requests.Timeout, Exception) as e:
            print()  # newline after partial output
            if attempt < retries - 1:
                wait = 2 ** attempt
                out(f"\n[!] Chat error (attempt {attempt+1}/{retries}), retrying in {wait}s: {e}", style="yellow")
                time.sleep(wait)
            else:
                raise


# ---------- Indexing ----------

def folder_hash(folder: Path) -> str:
    """Fingerprint folder contents so we know when to rebuild."""
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(folder)).encode())
            h.update(str(f.stat().st_mtime_ns).encode())
    return h.hexdigest()[:16]


def build_index(folder: Path, embed_model: str, collection):
    supported = (".txt", ".md", ".pdf", ".docx")
    files = [f for f in folder.rglob("*") if f.suffix.lower() in supported]
    if not files:
        out(f"No supported files found in {folder} (looked for {supported})", style="red")
        sys.exit(1)

    out(f"Indexing {len(files)} file(s) from {folder}...")
    doc_id = 0
    for f in files:
        text = extract_text(f)
        chunks = chunk_text(text, source=str(f.relative_to(folder)))
        if not chunks:
            continue
        out(f"  - {f.relative_to(folder)}: {len(chunks)} chunks")
        for c in chunks:
            vec = embed(c["text"], embed_model)
            collection.add(
                ids=[f"doc_{doc_id}"],
                embeddings=[vec],
                documents=[c["text"]],
                metadatas=[{"source": c["source"]}],
            )
            doc_id += 1
    out(f"Indexed {doc_id} chunks total.\n", style="green")


def retrieve(query: str, embed_model: str, collection, k=TOP_K):
    vec = embed(query, embed_model)
    results = collection.query(query_embeddings=[vec], n_results=k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return list(zip(docs, metas))


# ---------- Main loop ----------

def main():
    parser = argparse.ArgumentParser(description="Local folder-based LLM tutor")
    parser.add_argument("folder", type=str, help="Path to folder of study materials")
    parser.add_argument("--model", default="qwen2.5:14b", help="Ollama chat model")
    parser.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model")
    parser.add_argument("--rebuild", action="store_true", help="Force re-index the folder")
    parser.add_argument("--k", type=int, default=TOP_K, help="Number of chunks to retrieve per query")
    parser.add_argument(
        "--index-dir",
        type=str,
        default=None,
        help="Where to store the local vector index (must be local disk, not CIFS/SMB/network mount). "
             "Defaults to ~/.folder_tutor_indexes/<folder-name-hash>",
    )
    args = parser.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        out(f"Not a folder: {folder}", style="red")
        sys.exit(1)

    if args.index_dir:
        db_path = Path(args.index_dir).expanduser().resolve()
    else:
        # Default: store index in home dir, keyed by folder path hash.
        # This avoids writing SQLite/HNSW files onto network mounts (CIFS/SMB),
        # which reliably throws "attempt to write a readonly database".
        key = hashlib.sha256(str(folder).encode()).hexdigest()[:12]
        db_path = Path.home() / ".folder_tutor_indexes" / f"{folder.name}_{key}"
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))

    current_hash = folder_hash(folder)
    hash_file = db_path / "folder_hash.txt"
    needs_build = args.rebuild or not hash_file.exists() or hash_file.read_text().strip() != current_hash

    collection_name = "tutor_docs"
    if needs_build:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        collection = client.create_collection(collection_name)
        build_index(folder, args.embed_model, collection)
        hash_file.write_text(current_hash)
    else:
        collection = client.get_collection(collection_name)
        out(f"Using existing index for {folder} (unchanged since last run).\n", style="cyan")

    out(f"Tutor ready. Model: {args.model} | Folder: {folder}", style="bold green")
    out("Type your questions, 'quiz me on <topic>', or 'exit' to quit.\n")

    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        hits = retrieve(user_input, args.embed_model, collection, k=args.k)
        context = "\n\n---\n\n".join(
            f"[Source: {m['source']}]\n{d}" for d, m in hits
        )

        user_msg = f"CONTEXT:\n{context}\n\nQUESTION: {user_input}"
        history.append({"role": "user", "content": user_msg})

        print("\nTutor: ", end="")
        reply = chat_stream(history, args.model)
        # Store the clean reply (not the injected context) in history
        history[-1] = {"role": "user", "content": user_input}
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()