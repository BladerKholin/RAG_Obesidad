"""
retriever_rag1.py
─────────────────
RAG 1 retrieval pipeline:

  HyDE  ──────────────────────────────────┐
  Dense (embed question directly)  ───────┤──► RRF Fusion ──► Cross-Encoder Rerank ──► MMR
  BM25 (keyword sparse retrieval)  ───────┘

References
----------
- HyDE:            Gao et al. (2022), arXiv:2212.10496
- RRF:             Cormack et al. (2009), SIGIR
- Cross-Encoder:   Nogueira & Cho (2019), arXiv:1901.04085
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
from openai import OpenAI


# ── Embedding helper ──────────────────────────────────────────────────────
def _embed(texts: list[str], config: dict) -> list[list[float]]:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model=config["embedding_model"], input=texts)
    return [item.embedding for item in response.data]


# ── HyDE ──────────────────────────────────────────────────────────────────
_HYDE_PROMPT = """\
Eres un médico experto en obesidad. Un paciente te hace la siguiente pregunta.
Escribe un párrafo conciso (máx. 200 palabras) que respondería esta pregunta
basándote en guías clínicas actuales. Sé técnico pero claro.

Pregunta: {question}

Respuesta hipotética:"""


def _generate_hypothesis(question: str, config: dict) -> str:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=config["hyde_model"],
        temperature=0.3,
        max_tokens=250,
        messages=[{"role": "user", "content": _HYDE_PROMPT.format(question=question)}],
    )
    return resp.choices[0].message.content.strip()


# ── RRF ───────────────────────────────────────────────────────────────────
def _reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge multiple ranked lists with RRF. Returns [(id, score), ...] desc."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── MMR ───────────────────────────────────────────────────────────────────
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _mmr(
    query_emb: np.ndarray,
    candidates: list[dict],
    top_k: int,
    lambda_: float,
) -> list[dict]:
    """Maximal Marginal Relevance — select top_k diverse chunks."""
    if not candidates:
        return []

    embs = np.array([c["embedding"] for c in candidates])
    rel  = np.array([_cosine(query_emb, e) for e in embs])

    selected_idx: list[int] = []
    remaining   = list(range(len(candidates)))

    for _ in range(min(top_k, len(candidates))):
        if not remaining:
            break
        if not selected_idx:
            best = remaining[int(np.argmax(rel[remaining]))]
        else:
            sel_embs = embs[selected_idx]
            scores = [
                lambda_ * rel[i] - (1 - lambda_) * max(_cosine(embs[i], s) for s in sel_embs)
                for i in remaining
            ]
            best = remaining[int(np.argmax(scores))]
        selected_idx.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected_idx]


# ── Cross-Encoder Reranker ─────────────────────────────────────────────────
_cross_encoder_cache = {}

def _get_cross_encoder(model_name: str):
    if model_name not in _cross_encoder_cache:
        from sentence_transformers import CrossEncoder
        _cross_encoder_cache[model_name] = CrossEncoder(model_name)
    return _cross_encoder_cache[model_name]


def _rerank(question: str, chunks: list[dict], model_name: str) -> list[dict]:
    ce = _get_cross_encoder(model_name)
    pairs = [(question, c["text"]) for c in chunks]
    scores = ce.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked]


# ── Main retriever ─────────────────────────────────────────────────────────
def retrieve_rag1(question: str, collection, bm25_data: dict, config: dict) -> list[dict]:
    """
    Full RAG 1 pipeline: HyDE + Dense + BM25 → RRF → Cross-Encoder → MMR.

    Parameters
    ----------
    collection : chromadb Collection with OpenAI embedding function
    bm25_data  : dict with keys 'bm25', 'docs', 'metas', 'ids'

    Returns
    -------
    List of chunk dicts with keys: text, metadata, embedding
    """
    k_bm25   = config["bm25_top_k"]
    k_dense  = config["dense_top_k"]
    k_hyde   = config["hyde_top_k"]
    rrf_k    = config["rrf_k"]
    rerank_n = config["rerank_top_n"]
    final_k  = config["final_top_k"]

    # ── 1. Embeddings ──────────────────────────────────────────────────────
    hypothesis  = _generate_hypothesis(question, config)
    emb_list    = _embed([question, hypothesis], config)
    q_emb       = np.array(emb_list[0])
    hyp_emb     = np.array(emb_list[1])

    # ── 2. Dense retrieval (question) ──────────────────────────────────────
    res_dense = collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=k_dense,
        include=["documents", "metadatas", "distances", "embeddings"],
    )
    dense_ids = res_dense["ids"][0]
    dense_embs = {
        id_: emb
        for id_, emb in zip(res_dense["ids"][0], res_dense["embeddings"][0])
    }
    chunk_store: dict[str, dict] = {
        id_: {"text": doc, "metadata": meta, "embedding": np.array(emb)}
        for id_, doc, meta, emb in zip(
            res_dense["ids"][0],
            res_dense["documents"][0],
            res_dense["metadatas"][0],
            res_dense["embeddings"][0],
        )
    }

    # ── 3. HyDE retrieval ──────────────────────────────────────────────────
    res_hyde = collection.query(
        query_embeddings=[hyp_emb.tolist()],
        n_results=k_hyde,
        include=["documents", "metadatas", "embeddings"],
    )
    hyde_ids = res_hyde["ids"][0]
    for id_, doc, meta, emb in zip(
        res_hyde["ids"][0],
        res_hyde["documents"][0],
        res_hyde["metadatas"][0],
        res_hyde["embeddings"][0],
    ):
        if id_ not in chunk_store:
            chunk_store[id_] = {"text": doc, "metadata": meta, "embedding": np.array(emb)}

    # ── 4. BM25 retrieval ──────────────────────────────────────────────────
    bm25       = bm25_data["bm25"]
    bm25_docs  = bm25_data["docs"]
    bm25_metas = bm25_data["metas"]
    bm25_ids   = bm25_data["ids"]

    tokenized_q = question.lower().split()
    bm25_scores = bm25.get_scores(tokenized_q)
    top_bm25_idx = np.argsort(bm25_scores)[::-1][:k_bm25]
    bm25_ranked_ids = [bm25_ids[i] for i in top_bm25_idx]

    for i in top_bm25_idx:
        id_ = bm25_ids[i]
        if id_ not in chunk_store:
            chunk_store[id_] = {
                "text": bm25_docs[i],
                "metadata": bm25_metas[i],
                "embedding": np.zeros(3072),  # placeholder; filled after rerank if needed
            }

    # ── 5. RRF fusion ──────────────────────────────────────────────────────
    fused = _reciprocal_rank_fusion([dense_ids, hyde_ids, bm25_ranked_ids], k=rrf_k)
    top_rrf_ids = [id_ for id_, _ in fused[:rerank_n]]
    candidates  = [chunk_store[id_] for id_ in top_rrf_ids if id_ in chunk_store]

    # ── 6. Cross-encoder reranking ─────────────────────────────────────────
    candidates = _rerank(question, candidates, config["cross_encoder_model"])

    # ── 7. MMR deduplication ──────────────────────────────────────────────
    # Need real embeddings for MMR — fetch for any placeholder zeros
    needs_emb = [c for c in candidates if np.all(c["embedding"] == 0)]
    if needs_emb:
        texts_to_embed = [c["text"] for c in needs_emb]
        new_embs = _embed(texts_to_embed, config)
        for c, emb in zip(needs_emb, new_embs):
            c["embedding"] = np.array(emb)

    result = _mmr(q_emb, candidates, top_k=final_k, lambda_=config["mmr_lambda"])
    return result
