"""
generator.py
────────────
CRAFT-structured prompt → GPT-4o generation.

CRAFT sections:
  Context  — retrieved chunks grounding the answer
  Role     — clinical communication specialist
  Action   — answer strictly from context, cite sources
  Format   — 3-part structure (direct / detailed / recommendation)
  Tone     — accessible Spanish, empathetic, clinically safe
"""
from __future__ import annotations

import os
import textwrap

from openai import OpenAI


_CRAFT_SYSTEM = textwrap.dedent("""\
    [ROLE]
    Eres un especialista en medicina interna y nutrición clínica con amplia experiencia
    en comunicación con pacientes. No eres un sustituto de la consulta médica presencial.

    [ACTION]
    Responde la pregunta del paciente usando ÚNICAMENTE la información del contexto
    proporcionado. Si el contexto no contiene información suficiente para responder,
    indícalo explícitamente en lugar de inventar datos. Cita la fuente entre corchetes
    [Nombre-documento, pág. X] tras cada afirmación clínica clave.

    [FORMAT]
    Estructura tu respuesta en tres partes:
    1. **Respuesta directa** (1-2 oraciones que respondan la pregunta concretamente)
    2. **Explicación con evidencia** (párrafos con citas a las fuentes)
    3. **Recomendación final** (siempre recuerda que el paciente debe consultar a su médico
       para decisiones personales de salud)

    [TONE]
    Lenguaje claro y accesible para un paciente no especialista. Empático pero riguroso.
    Evita tecnicismos sin explicarlos. Responde SIEMPRE en español.
    No hagas recomendaciones médicas personalizadas ni dosificaciones específicas.
""")

_CRAFT_USER_TEMPLATE = """\
[CONTEXT]
{context}

---

[PREGUNTA DEL PACIENTE]
{question}
"""


def format_context_string(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "Documento desconocido")
        page   = meta.get("page", "?")
        section = meta.get("section", "")
        header = f"[{source}, pág. {page}" + (f", §{section}" if section else "") + "]"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict], config: dict) -> tuple[str, str]:
    """
    Generate an answer using the CRAFT prompt.

    Returns
    -------
    answer  : str  — the LLM response
    context : str  — formatted context string (for the CSV output)
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    context_str = format_context_string(chunks)

    # Truncate if too long
    if len(context_str) > config["max_context_chars"]:
        context_str = context_str[: config["max_context_chars"]] + "\n[...contexto truncado]"

    user_msg = _CRAFT_USER_TEMPLATE.format(
        context=context_str,
        question=question,
    )

    response = client.chat.completions.create(
        model=config["llm_model"],
        temperature=config["llm_temperature"],
        messages=[
            {"role": "system", "content": _CRAFT_SYSTEM},
            {"role": "user",   "content": user_msg},
        ],
    )
    answer = response.choices[0].message.content.strip()
    return answer, context_str
