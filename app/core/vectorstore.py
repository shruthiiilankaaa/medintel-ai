"""
app/core/vectorstore.py
HuggingFace embeddings + Supabase pgvector vector store management.
Handles: embeddings, storing documents, semantic search.
"""

import logging
import json
from typing import List, Tuple

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Database Engine ───────────────────────────────────────────────────────────

engine = create_engine(
    settings.supabase_db_url,
    pool_pre_ping=True,
    pool_recycle=300,
)

# ── Singleton embedding model ────────────────────────────────────────────────

_embedding_model: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Load the HuggingFace sentence-transformer model once and cache it.
    """
    global _embedding_model

    if _embedding_model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")

        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("Embedding model loaded.")

    return _embedding_model


# ── Operations ───────────────────────────────────────────────────────────────

def add_documents(chunks: List[Document]) -> int:
    """
    Embed and store chunks in Supabase pgvector.
    """
    if not chunks:
        return 0

    embeddings_model = get_embeddings()

    texts = [chunk.page_content for chunk in chunks]
    embeddings = embeddings_model.embed_documents(texts)

    rows = [
        {
            "content": chunk.page_content,
            "metadata": json.dumps(chunk.metadata),
            "embedding": str(embedding),
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]

    insert_sql = text("""
        INSERT INTO documents (content, metadata, embedding)
        VALUES (:content, :metadata, :embedding)
    """)
    batch_size = 200
    max_retries = 2

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        for attempt in range(max_retries + 1):
            try:
                with engine.begin() as conn:
                    conn.execute(insert_sql, batch)
                break
            except OperationalError as exc:
                if attempt == max_retries:
                    raise
                logger.warning(
                    f"Batch {start // batch_size + 1} failed (attempt {attempt + 1}/{max_retries + 1}): {exc}. Retrying..."
                )

    logger.info(f"Added {len(chunks)} chunks to Supabase.")
    return len(chunks)


def similarity_search_with_scores(
    query: str,
    k: int | None = None,
) -> List[Tuple[str, float]]:
    """
    Return top-k relevant chunks using pgvector similarity search.
    """
    k = k or settings.top_k_docs

    embeddings_model = get_embeddings()
    query_embedding = embeddings_model.embed_query(query)

    with engine.begin() as conn:
        result = conn.execute(
            text("""
                SELECT content, metadata, similarity
                FROM match_documents(
                    CAST(:query_embedding AS vector),
                    :match_count
                )
            """),
            {
                "query_embedding": str(query_embedding),
                "match_count": k,
            },
        )

        rows = result.fetchall()

    logger.info(f"Retrieved {len(rows)} similar documents.")

    return rows


def collection_size() -> int:
    """
    Return number of stored chunks.
    """
    with engine.begin() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) FROM documents")
        )

        count = result.scalar()

    return count


def source_exists(source: str) -> bool:
    """
    Return True if any chunk with metadata->>'source' matching `source` exists.
    """
    with engine.begin() as conn:
        result = conn.execute(
            text("SELECT 1 FROM documents WHERE metadata->>'source' = :source LIMIT 1"),
            {"source": source},
        )
        return result.first() is not None


def delete_by_source(source: str) -> int:
    """
    Delete all chunks whose metadata->>'source' matches `source`.
    Returns the number of deleted rows.
    """
    with engine.begin() as conn:
        result = conn.execute(
            text("DELETE FROM documents WHERE metadata->>'source' = :source"),
            {"source": source},
        )
        deleted = result.rowcount or 0

    logger.info(f"Deleted {deleted} chunks for source '{source}'.")
    return deleted


def clear_collection() -> None:
    """
    Delete all documents from Supabase documents table.
    """
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM documents")
        )

    logger.warning("Supabase vector store cleared.")