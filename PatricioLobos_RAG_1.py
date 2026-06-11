#!/usr/bin/env python3
"""
PatricioLobos_RAG_1.py
══════════════════════
RAG 1 — HyDE + Hybrid BM25/Dense + RRF + Cross-Encoder Rerank + MMR

Usage
-----
    python PatricioLobos_RAG_1.py preguntas.csv

Input  : CSV with columns  id, pregunta
Output : respuestas.csv with columns  id, respuesta, contexto
"""
import csv
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ── Load environment ───────────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")
if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("ERROR: OPENAI_API_KEY not found in .env")

from rag_pipeline.config import CONFIG
from rag_pipeline.corpus_builder import build_corpus, load_rag1_resources
from rag_pipeline.retriever_rag1 import retrieve_rag1
from rag_pipeline.generator import generate_answer


def read_questions(path: str) -> list[tuple[str, str]]:
    """Read CSV → list of (id, question). Handles both comma and semicolon delimiters."""
    questions = []
    with open(path, newline="", encoding="utf-8") as f:
        # Sniff delimiter
        sample = f.read(1024)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        reader = csv.reader(f, dialect)
        for i, row in enumerate(reader):
            if i == 0 and row[0].strip().lower() in ("id", "numero", "num", "#"):
                continue  # skip header
            if len(row) >= 2:
                qid  = row[0].strip()
                text = row[1].strip().strip('"')
                if qid and text:
                    questions.append((qid, text))
    return questions


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python PatricioLobos_RAG_1.py preguntas.csv")

    input_path  = sys.argv[1]
    output_path = "respuestas.csv"

    print("=" * 60)
    print("RAG 1 — HyDE + Hybrid + Cross-Encoder Rerank")
    print("=" * 60)

    # ── Step 1: Build / load corpus index ──────────────────────────────────
    print("\n[1/3] Corpus …")
    build_corpus(CONFIG)
    collection, bm25_data = load_rag1_resources(CONFIG)
    print(f"  Collection size: {collection.count()} chunks")

    # ── Step 2: Read questions ─────────────────────────────────────────────
    questions = read_questions(input_path)
    print(f"\n[2/3] Processing {len(questions)} questions …")

    # ── Step 3: Answer each question ───────────────────────────────────────
    rows = []
    for i, (qid, question) in enumerate(questions, 1):
        print(f"  [{i:>3}/{len(questions)}] {question[:70]}…" if len(question) > 70
              else f"  [{i:>3}/{len(questions)}] {question}")
        try:
            chunks  = retrieve_rag1(question, collection, bm25_data, CONFIG)
            answer, context = generate_answer(question, chunks, CONFIG)
        except Exception as exc:
            print(f"    ✗ Error: {exc}")
            answer  = f"Error al procesar la pregunta: {exc}"
            context = ""

        rows.append({"id": qid, "respuesta": answer, "contexto": context})

    # ── Write output ───────────────────────────────────────────────────────
    print(f"\n[3/3] Writing {output_path} …")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "respuesta", "contexto"],
                                quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ Done — {len(rows)} answers written to {output_path}")


if __name__ == "__main__":
    main()
