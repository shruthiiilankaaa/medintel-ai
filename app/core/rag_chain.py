import os
import logging
from dataclasses import dataclass
from typing import List, Optional
from groq import Groq
from langchain.schema import Document

from app.core.vectorstore import similarity_search_with_scores
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class Citation:
    source: str
    page: int
    chunk_text: str
    score: float


@dataclass
class RAGResponse:
    answer: str
    citations: List[Citation]
    confidence: float
    query: str
    context_used: str = ""


SYSTEM_PROMPT = """
You are MedIntel AI, a medical document assistant.

Answer ONLY using the provided context.
If the answer is not contained in the context, say:
'I could not find sufficient information in the uploaded documents.'
"""


def build_prompt(query: str, docs: List[Document]) -> str:
    context = "\n\n---\n\n".join(
        f"[{doc.metadata.get('citation', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )

    return f"""
{SYSTEM_PROMPT}

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""


def compute_confidence(scores: List[float]) -> float:
    if not scores:
        return 0.0

    top_scores = sorted(scores, reverse=True)[:2]
    return round(sum(top_scores) / len(top_scores), 3)


def generate_answer(prompt: str) -> str:
    client = Groq(api_key=settings.groq_api_key)

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1500,
    )

    text = response.choices[0].message.content
    return (text or "").strip() or "The model returned an empty answer."


def answer_query(query: str, top_k: Optional[int] = None) -> RAGResponse:
    k = top_k if top_k is not None else settings.top_k_docs
    results = similarity_search_with_scores(
        query,
        k=k,
    )

    if not results:
        return RAGResponse(
            answer="No documents uploaded yet.",
            citations=[],
            confidence=0.0,
            query=query,
        )

    citations = []
    strong_docs = []
    scores = []

    for item in results:

        # Handle both:
        # (Document, score)
        # (content, metadata, score)

        if len(item) == 2:
            doc, score = item

        elif len(item) == 3:
            content, metadata, score = item

            if isinstance(metadata, str):
                import json
                metadata = json.loads(metadata)

            doc = Document(
                page_content=content,
                metadata=metadata or {}
            )

        else:
            continue

        citations.append(
            Citation(
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page", 0),
                chunk_text=doc.page_content[:300],
                score=round(float(score), 3),
            )
        )

        if score >= settings.confidence_threshold:
            strong_docs.append(doc)
            scores.append(float(score))

    context_docs = (
        strong_docs
        if strong_docs
        else [
            item[0] if len(item) == 2
            else Document(
                page_content=item[0],
                metadata=item[1] if isinstance(item[1], dict) else {}
            )
            for item in results[:2]
        ]
    )

    try:
        prompt = build_prompt(
            query=query,
            docs=context_docs,
        )

        answer = generate_answer(prompt)

    except Exception as e:
        logger.exception("Groq generation failed")
        answer = f"Error generating answer: {str(e)}"

    confidence = compute_confidence(scores)

    return RAGResponse(
        answer=answer,
        citations=citations,
        confidence=confidence,
        query=query,
    )