"""
Shared configuration for both RAG systems.
Modify CONFIG to experiment with different hyperparameters.
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

CONFIG = {
    # ── Paths ──────────────────────────────────────────────────────────────
    "docs_dir":          str(BASE_DIR / "documentos"),
    "chroma_db_rag1":    str(BASE_DIR / "chroma_db_rag1"),
    "chroma_db_raptor":  str(BASE_DIR / "chroma_db_raptor"),
    "bm25_index_path":   str(BASE_DIR / "bm25_index.pkl"),
    "raptor_meta_path":  str(BASE_DIR / "raptor_meta.json"),

    # ── Chunking ───────────────────────────────────────────────────────────
    "chunk_max_tokens":  512,

    # ── Embeddings ─────────────────────────────────────────────────────────
    "embedding_model":   "text-embedding-3-large",
    "embed_batch_size":  64,

    # ── Retrieval — RAG 1 ──────────────────────────────────────────────────
    "bm25_top_k":        20,
    "dense_top_k":       20,
    "hyde_top_k":        20,
    "rrf_k":             60,      # RRF constant (Cormack 2009)
    "rerank_top_n":      15,      # candidates sent to cross-encoder
    "final_top_k":       5,       # chunks sent to LLM
    "mmr_lambda":        0.7,     # relevance vs. diversity trade-off
    "hyde_model":        "gpt-4o-mini",
    "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-12-v2",

    # ── RAPTOR — RAG 2 ─────────────────────────────────────────────────────
    "raptor_max_levels":    2,    # number of summary levels above leaves
    "raptor_cluster_size":  8,    # target chunks per cluster
    "raptor_min_clusters":  2,
    "raptor_summary_model": "gpt-4o-mini",
    "step_back_model":      "gpt-4o-mini",
    "raptor_final_top_k":   5,
    "raptor_dense_top_k":   10,   # per level

    # ── Generation ─────────────────────────────────────────────────────────
    "llm_model":         "gpt-4o",
    "llm_temperature":   0.0,
    "max_context_chars": 12_000,  # ~3k tokens of context

    # ── Corpus — PDFs to download ──────────────────────────────────────────
    "corpus_urls": [],
}
