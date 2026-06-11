"""
raptor_builder.py
─────────────────
Builds the RAPTOR hierarchical index for RAG 2.

Algorithm (Sarthi et al., ICLR 2024, arXiv:2401.18059):
  1. Embed all leaf chunks
  2. Reduce dimensions (PCA) → cluster (GMM)
  3. LLM summarises each cluster → level-1 summaries
  4. Recurse on summaries (level-2, …)
  5. Index all levels in ChromaDB (one collection per level)

The tree is persisted; subsequent runs reuse it.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


# ── Embedding (batched) ───────────────────────────────────────────────────
def _embed_batch(texts: list[str], config: dict) -> list[list[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    batch_size = config["embed_batch_size"]
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=config["embedding_model"], input=batch)
        embeddings.extend([item.embedding for item in resp.data])
    return embeddings


# ── GMM clustering ────────────────────────────────────────────────────────
def _cluster(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    """PCA → GMM hard labels."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    n_samples, n_features = embeddings.shape
    n_components = min(50, n_samples - 1, n_features)
    if n_components > 1:
        pca = PCA(n_components=n_components, random_state=42)
        reduced = pca.fit_transform(embeddings)
    else:
        reduced = embeddings

    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="diag",
        random_state=42,
        max_iter=200,
    )
    gmm.fit(reduced)
    return gmm.predict(reduced)


# ── LLM summarisation ─────────────────────────────────────────────────────
_SUMMARY_PROMPT = """\
Eres un experto médico. Resume los siguientes fragmentos de documentos sobre obesidad
en UN párrafo conciso (máx. 200 palabras) capturando los puntos clave. Responde en español.

FRAGMENTOS:
{texts}

RESUMEN:"""


def _summarise_cluster(texts: list[str], config: dict) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    combined = "\n\n---\n\n".join(texts[:10])  # cap at 10 to limit tokens
    resp = client.chat.completions.create(
        model=config["raptor_summary_model"],
        temperature=0.1,
        max_tokens=300,
        messages=[
            {"role": "user", "content": _SUMMARY_PROMPT.format(texts=combined)}
        ],
    )
    return resp.choices[0].message.content.strip()


# ── ChromaDB helpers ──────────────────────────────────────────────────────
def _get_raptor_collection(db_path: str, level: int, config: dict):
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    ef = OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name=config["embedding_model"],
    )
    client = chromadb.PersistentClient(path=db_path)
    col = client.get_or_create_collection(
        name=f"raptor_level_{level}",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return col


# ── Build one level ───────────────────────────────────────────────────────
def _build_level(
    parent_chunks: list[dict],
    embeddings: list[list[float]],
    level: int,
    config: dict,
    db_path: str,
) -> tuple[list[dict], list[list[float]]]:
    """Cluster parent chunks, summarise, return summary chunks + their embeddings."""
    n = len(parent_chunks)
    n_clusters = max(
        config["raptor_min_clusters"],
        n // config["raptor_cluster_size"],
    )
    n_clusters = min(n_clusters, n - 1)

    if n_clusters < 2:
        log.info(f"  Level {level}: too few chunks ({n}), stopping recursion.")
        return [], []

    log.info(f"  Level {level}: {n} chunks → {n_clusters} clusters")
    emb_array = np.array(embeddings)
    labels = _cluster(emb_array, n_clusters)

    summaries, summary_texts = [], []
    for cid in range(n_clusters):
        indices = [i for i, l in enumerate(labels) if l == cid]
        if not indices:
            continue
        cluster_texts = [parent_chunks[i]["text"] for i in indices]
        summary = _summarise_cluster(cluster_texts, config)
        summaries.append({
            "text": summary,
            "metadata": {
                "source":        f"RAPTOR_L{level}_C{cid}",
                "raptor_level":  level,
                "cluster_id":    cid,
                "page":          "–",
                "section":       f"Resumen nivel {level}",
            },
        })
        summary_texts.append(summary)

    # Index summaries in ChromaDB
    col = _get_raptor_collection(db_path, level, config)
    ids   = [f"l{level}_c{i}" for i in range(len(summaries))]
    docs  = [s["text"]     for s in summaries]
    metas = [s["metadata"] for s in summaries]
    col.add(ids=ids, documents=docs, metadatas=metas)
    log.info(f"  Level {level}: {len(summaries)} summaries indexed.")

    # Embed summaries for next level
    summary_embs = _embed_batch(summary_texts, config)
    return summaries, summary_embs


# ── Public API ─────────────────────────────────────────────────────────────
def build_raptor_tree(chunks: list[dict], config: dict) -> None:
    """
    Build the full RAPTOR tree from leaf chunks.
    Persists to chroma_db_raptor + raptor_meta.json.
    Idempotent — skips if already built.
    """
    db_path   = config["chroma_db_raptor"]
    meta_path = config["raptor_meta_path"]

    if Path(meta_path).exists():
        log.info("RAPTOR index already exists — skipping build.")
        return

    log.info("Building RAPTOR tree …")
    Path(db_path).mkdir(parents=True, exist_ok=True)

    # ── Level 0: leaf chunks ──────────────────────────────────────────────
    log.info(f"  Level 0: indexing {len(chunks)} leaf chunks …")
    col0 = _get_raptor_collection(db_path, 0, config)
    texts = [c["text"] for c in chunks]
    metas = [c["metadata"] for c in chunks]
    ids   = [f"l0_{i:05d}" for i in range(len(chunks))]

    batch = 100
    for start in range(0, len(ids), batch):
        col0.add(
            ids=ids[start : start + batch],
            documents=texts[start : start + batch],
            metadatas=metas[start : start + batch],
        )

    # Embed leaves
    log.info("  Embedding leaf chunks …")
    leaf_embs = _embed_batch(texts, config)

    # ── Levels 1 … max_levels ─────────────────────────────────────────────
    current_chunks = chunks
    current_embs   = leaf_embs
    levels_built   = [0]

    for level in range(1, config["raptor_max_levels"] + 1):
        new_chunks, new_embs = _build_level(
            current_chunks, current_embs, level, config, db_path
        )
        if not new_chunks:
            break
        current_chunks = new_chunks
        current_embs   = new_embs
        levels_built.append(level)

    # Persist metadata
    meta = {"levels": levels_built, "db_path": db_path}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    log.info(f"RAPTOR tree built: {levels_built} levels.")


def get_raptor_collections(config: dict) -> list:
    """Return list of ChromaDB collections for all RAPTOR levels."""
    import json as _json

    meta_path = config["raptor_meta_path"]
    with open(meta_path) as f:
        meta = _json.load(f)

    collections = []
    for level in meta["levels"]:
        col = _get_raptor_collection(config["chroma_db_raptor"], level, config)
        collections.append(col)
    return collections
