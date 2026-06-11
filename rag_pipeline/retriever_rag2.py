"""
retriever_rag2.py
─────────────────
RAG 2 retrieval pipeline:

  Step-Back abstraction ──────────────────┐
  Direct dense (question embedding) ──────┤──► RRF Fusion ──► MMR
  (searches across ALL RAPTOR levels)     ┘

References
----------
- RAPTOR:      Sarthi et al. (ICLR 2024), arXiv:2401.18059
- Step-Back:   Zheng et al. (2023, Google DeepMind), arXiv:2310.06117
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
from openai import OpenAI


# ── Step-Back prompting ───────────────────────────────────────────────────
_STEP_BACK_PROMPT = """\
Un paciente con obesidad hace la siguiente pregunta específica.
Genera una versión MÁS GENERAL de esta pregunta que capture el concepto médico
subyacente. Responde ÚNICAMENTE con la pregunta abstracta, sin explicaciones.

Pregunta original: {question}

Pregunta abstracta:"""


def _step_back(question: str, config: dict) -> str:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=config["step_back_model"],
        temperature=0.2,
        max_tokens=100,
        messages=[
            {"role": "user", "content": _STEP_BACK_PROMPT.format(question=question)}
        ],
    )
    return resp.choices[0].message.content.strip()


# ── Embedding ─────────────────────────────────────────────────────────────
def _embed(texts: list[str], config: dict) -> list[list[float]]:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.embeddings.create(model=config["embedding_model"], input=texts)
    return [item.embedding for item in resp.data]


# ── RRF ───────────────────────────────────────────────────────────────────
def _rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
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
    if not candidates:
        return []

    embs = np.array([c["embedding"] for c in candidates])
    rel  = np.array([_cosine(query_emb, e) for e in embs])
    selected: list[int] = []
    remaining = list(range(len(candidates)))

    for _ in range(min(top_k, len(candidates))):
        if not remaining:
            break
        if not selected:
            best = remaining[int(np.argmax(rel[remaining]))]
        else:
            sel_embs = embs[selected]
            scores = [
                lambda_ * rel[i]
                - (1 - lambda_) * max(_cosine(embs[i], s) for s in sel_embs)
                for i in remaining
            ]
            best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]


# ── Query one RAPTOR level ─────────────────────────────────────────────────
def _query_collection(collection, query_emb: list[float], k: int):
    res = collection.query(
        query_embeddings=[query_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "embeddings"],
    )
    results = []
    for id_, doc, meta, emb in zip(
        res["ids"][0],
        res["documents"][0],
        res["metadatas"][0],
        res["embeddings"][0],
    ):
        results.append({
            "id":        id_,
            "text":      doc,
            "metadata":  meta,
            "embedding": np.array(emb),
        })
    return results


# ── Main retriever ─────────────────────────────────────────────────────────
def retrieve_rag2(question: str, raptor_collections: list, config: dict) -> list[dict]:
    """
    RAG 2 pipeline: Step-Back + Direct → search all RAPTOR levels → RRF → MMR.

    Parameters
    ----------
    raptor_collections : list of ChromaDB collections [level_0, level_1, ...]

    Returns
    -------
    List of chunk dicts with keys: text, metadata, embedding
    """
    k_per_level = config["raptor_dense_top_k"]
    final_k     = config["raptor_final_top_k"]
    rrf_k       = config["rrf_k"]

    # ── 1. Step-Back abstraction ──────────────────────────────────────────
    abstract_q = _step_back(question, config)

    # ── 2. Embed both queries ─────────────────────────────────────────────
    emb_list  = _embed([question, abstract_q], config)
    q_emb     = np.array(emb_list[0])
    abs_emb   = np.array(emb_list[1])

    # ── 3. Query all RAPTOR levels with both queries ───────────────────────
    chunk_store: dict[str, dict] = {}
    direct_ids: list[str]   = []
    abstract_ids: list[str] = []

    for col in raptor_collections:
        if col.count() == 0:
            continue
        direct_res   = _query_collection(col, q_emb.tolist(),   k_per_level)
        abstract_res = _query_collection(col, abs_emb.tolist(), k_per_level)

        for r in direct_res:
            uid = r["id"]
            if uid not in chunk_store:
                chunk_store[uid] = r
            if uid not in direct_ids:
                direct_ids.append(uid)

        for r in abstract_res:
            uid = r["id"]
            if uid not in chunk_store:
                chunk_store[uid] = r
            if uid not in abstract_ids:
                abstract_ids.append(uid)

    # ── 4. RRF fusion ──────────────────────────────────────────────────────
    fused = _rrf([direct_ids, abstract_ids], k=rrf_k)

    # Take top candidates
    top_ids    = [id_ for id_, _ in fused[: final_k * 4]]
    candidates = [chunk_store[id_] for id_ in top_ids if id_ in chunk_store]

    # ── 5. MMR for diversity ──────────────────────────────────────────────
    result = _mmr(q_emb, candidates, top_k=final_k, lambda_=config["mmr_lambda"])
    return result
