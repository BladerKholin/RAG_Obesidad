"""
corpus_builder.py
─────────────────
Builds the shared knowledge base used by both RAG systems:

1. Downloads PDFs from CONFIG["corpus_urls"] (skips on failure)
2. Converts every PDF in documentos/ with Docling
3. Chunks with HybridChunker (~512 tokens, semantic boundaries)
4. Indexes flat chunks → ChromaDB (RAG 1) + BM25 pickle
5. Returns chunks list for RAPTOR builder (RAG 2)

The index is persisted; subsequent runs skip rebuilding.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ── Docling ────────────────────────────────────────────────────────────────
def _load_docling():
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
    return DocumentConverter, HybridChunker


# ── ChromaDB ───────────────────────────────────────────────────────────────
def _get_chroma_collection(db_path: str, collection_name: str, api_key: str, embed_model: str):
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    ef = OpenAIEmbeddingFunction(api_key=api_key, model_name=embed_model)
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ── PDF download ───────────────────────────────────────────────────────────
def download_pdfs(config: dict) -> None:
    """Download missing PDFs; silently skips those already present or unreachable."""
    docs_dir = Path(config["docs_dir"])
    docs_dir.mkdir(exist_ok=True)

    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAG-research-bot/1.0)"}

    for entry in config.get("corpus_urls", []):
        dest = docs_dir / entry["filename"]
        if dest.exists():
            log.info(f"Already present: {entry['filename']}")
            continue
        try:
            log.info(f"Downloading: {entry['filename']} …")
            r = requests.get(entry["url"], headers=headers, timeout=60, stream=True)
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            log.info(f"  ✓ Saved ({dest.stat().st_size // 1024} KB)")
        except Exception as exc:
            log.warning(f"  ✗ Failed to download {entry['filename']}: {exc}")


# ── Docling conversion + chunking ──────────────────────────────────────────
def _convert_pdf(pdf_path: Path, chunker) -> list[dict]:
    """Convert a single PDF → list of chunk dicts."""
    DocumentConverter, _ = _load_docling()
    converter = DocumentConverter()
    try:
        result = converter.convert(str(pdf_path))
        dl_doc = result.document
    except Exception as exc:
        log.warning(f"Docling failed on {pdf_path.name}: {exc}")
        return []

    chunks = []
    for i, chunk in enumerate(chunker.chunk(dl_doc=dl_doc)):
        text = chunk.text.strip()
        if not text or len(text) < 50:
            continue

        # Extract metadata from chunk
        headings = []
        if hasattr(chunk, "meta") and hasattr(chunk.meta, "headings"):
            headings = chunk.meta.headings or []

        page_no = None
        if hasattr(chunk, "meta") and hasattr(chunk.meta, "origin"):
            origin = chunk.meta.origin
            if origin and hasattr(origin, "page_no"):
                page_no = origin.page_no

        chunks.append({
            "text":     text,
            "metadata": {
                "source":  pdf_path.name,
                "page":    str(page_no) if page_no is not None else "?",
                "section": headings[-1] if headings else "",
                "doc_id":  f"{pdf_path.stem}",
            },
        })

    log.info(f"  {pdf_path.name}: {len(chunks)} chunks")
    return chunks


def build_chunks(config: dict) -> list[dict]:
    """Run Docling on all PDFs in docs_dir → list of chunk dicts."""
    _, HybridChunker = _load_docling()
    chunker = HybridChunker(max_tokens=config["chunk_max_tokens"])

    docs_dir = Path(config["docs_dir"])
    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise RuntimeError(f"No PDFs found in {docs_dir}")

    all_chunks: list[dict] = []
    for pdf_path in tqdm(pdf_files, desc="Converting PDFs"):
        all_chunks.extend(_convert_pdf(pdf_path, chunker))

    log.info(f"Total chunks: {len(all_chunks)}")
    return all_chunks


# ── ChromaDB + BM25 indexing ───────────────────────────────────────────────
def _index_chunks(chunks: list[dict], collection, bm25_path: str) -> None:
    """Add chunks to ChromaDB and persist BM25 index."""
    from rank_bm25 import BM25Okapi

    ids, docs, metas = [], [], []
    for i, chunk in enumerate(chunks):
        ids.append(f"chunk_{i:05d}")
        docs.append(chunk["text"])
        metas.append(chunk["metadata"])

    # ChromaDB — add in batches to avoid payload limits
    batch = 100
    for start in tqdm(range(0, len(ids), batch), desc="Indexing ChromaDB"):
        collection.add(
            ids=ids[start : start + batch],
            documents=docs[start : start + batch],
            metadatas=metas[start : start + batch],
        )

    # BM25
    tokenized = [d.lower().split() for d in docs]
    bm25 = BM25Okapi(tokenized)
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": docs, "metas": metas, "ids": ids}, f)
    log.info(f"BM25 index saved → {bm25_path}")


# ── Public API ─────────────────────────────────────────────────────────────
def build_corpus(config: dict) -> list[dict]:
    """
    Main entry point.
    Returns the list of chunks (always, even if index already exists)
    so that RAPTOR can build on top of it.
    """
    api_key = os.environ["OPENAI_API_KEY"]
    db_path = config["chroma_db_rag1"]
    bm25_path = config["bm25_index_path"]

    # Check if already built
    marker = Path(db_path) / ".built"
    if marker.exists() and Path(bm25_path).exists():
        log.info("Corpus index already exists — loading chunks for RAPTOR.")
        with open(bm25_path, "rb") as f:
            data = pickle.load(f)
        # Reconstruct chunk list from BM25 pickle
        chunks = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(data["docs"], data["metas"])
        ]
        return chunks

    # Build from scratch
    download_pdfs(config)
    chunks = build_chunks(config)

    if not chunks:
        raise RuntimeError("No chunks produced — check PDFs and Docling installation.")

    collection = _get_chroma_collection(
        db_path, "obesidad_corpus", api_key, config["embedding_model"]
    )
    _index_chunks(chunks, collection, bm25_path)

    # Mark as built
    Path(db_path).mkdir(parents=True, exist_ok=True)
    marker.touch()
    log.info("Corpus index built successfully.")
    return chunks


def load_rag1_resources(config: dict):
    """Load ChromaDB collection + BM25 for RAG 1 retrieval."""
    import pickle
    api_key = os.environ["OPENAI_API_KEY"]
    collection = _get_chroma_collection(
        config["chroma_db_rag1"], "obesidad_corpus",
        api_key, config["embedding_model"]
    )
    with open(config["bm25_index_path"], "rb") as f:
        bm25_data = pickle.load(f)
    return collection, bm25_data
