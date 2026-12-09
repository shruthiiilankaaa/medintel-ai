"""
tests/test_pipeline.py
Unit + integration tests for the RAG pipeline.
Run with: pytest tests/ -v
"""
import pytest
import os
import tempfile
from unittest.mock import patch, MagicMock

# ── Ingestion tests ───────────────────────────────────────────────────────────

def test_chunk_documents():
    """Chunker should produce overlapping chunks with metadata."""
    from langchain.schema import Document
    from app.core.ingestion import chunk_documents

    docs = [Document(
        page_content="A " * 300,  # 600 chars, should split
        metadata={"source": "test.pdf", "page": 1, "total_pages": 1}
    )]
    chunks = chunk_documents(docs)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert "citation" in chunk.metadata
        assert "chunk_id" in chunk.metadata
        assert len(chunk.page_content) <= 600  # within chunk size


def test_chunk_preserves_metadata():
    """Each chunk should carry source and page from parent."""
    from langchain.schema import Document
    from app.core.ingestion import chunk_documents

    docs = [Document(
        page_content="Medical text " * 50,
        metadata={"source": "drug_guide.pdf", "page": 3, "total_pages": 10}
    )]
    chunks = chunk_documents(docs)
    for chunk in chunks:
        assert chunk.metadata["source"] == "drug_guide.pdf"
        assert chunk.metadata["page"] == 3


# ── Confidence scoring tests ───────────────────────────────────────────────────

def test_confidence_high():
    from app.core.rag_chain import compute_confidence
    assert compute_confidence([0.9, 0.85, 0.7]) >= 0.8


def test_confidence_low():
    from app.core.rag_chain import compute_confidence
    assert compute_confidence([0.2, 0.15]) < 0.3


def test_confidence_empty():
    from app.core.rag_chain import compute_confidence
    assert compute_confidence([]) == 0.0


# ── Schema / label tests ──────────────────────────────────────────────────────

def test_confidence_labels():
    from app.models.schemas import confidence_label
    assert confidence_label(0.8) == "High"
    assert confidence_label(0.5) == "Medium"
    assert confidence_label(0.2) == "Low"
    assert confidence_label(0.65) == "High"
    assert confidence_label(0.40) == "Medium"


# ── Prompt builder test ───────────────────────────────────────────────────────

def test_build_prompt_contains_query():
    from langchain.schema import Document
    from app.core.rag_chain import build_prompt

    docs = [Document(
        page_content="Aspirin inhibits COX-1 and COX-2 enzymes.",
        metadata={"citation": "drug_handbook.pdf — page 12"}
    )]
    prompt = build_prompt("What does aspirin inhibit?", docs)
    assert "aspirin" in prompt.lower()
    assert "COX-1" in prompt
    assert "drug_handbook.pdf" in prompt


# ── Vectorstore tests ─────────────────────────────────────────────────────────

def test_delete_by_source_mocks_connection():
    from app.core.vectorstore import delete_by_source

    mock_result = MagicMock()
    mock_result.rowcount = 5
    mock_conn = MagicMock()
    mock_conn.execute.return_value = mock_result

    with patch("app.core.vectorstore.engine") as mock_engine:
        mock_engine.begin.return_value.__enter__.return_value = mock_conn
        deleted = delete_by_source("antimicrobials.pdf")

    assert deleted == 5
    mock_conn.execute.assert_called_once()
    sql_arg, params_arg = mock_conn.execute.call_args[0]
    assert "DELETE FROM documents" in str(sql_arg)
    assert "metadata->>'source' = :source" in str(sql_arg)
    assert params_arg == {"source": "antimicrobials.pdf"}


def test_engine_pool_settings():
    from app.core.vectorstore import engine

    assert engine.pool._pre_ping is True
    assert engine.pool._recycle == 300


def test_add_documents_batches_of_200():
    from langchain.schema import Document
    from app.core.vectorstore import add_documents

    docs = [Document(page_content=f"chunk {i}", metadata={"source": "a.pdf", "page": 1}) for i in range(450)]
    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.return_value = [[0.1, 0.2]] * 450
    mock_conn = MagicMock()

    with patch("app.core.vectorstore.get_embeddings", return_value=mock_embeddings), \
         patch("app.core.vectorstore.engine") as mock_engine:
        mock_engine.begin.return_value.__enter__.return_value = mock_conn
        added = add_documents(docs)

    assert added == 450
    assert mock_conn.execute.call_count == 3
    batch_sizes = [len(call.args[1]) for call in mock_conn.execute.call_args_list]
    assert batch_sizes == [200, 200, 50]


def test_add_documents_retries_operational_error():
    from langchain.schema import Document
    from sqlalchemy.exc import OperationalError
    from app.core.vectorstore import add_documents

    docs = [Document(page_content="chunk 1", metadata={"source": "a.pdf", "page": 1})]
    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.return_value = [[0.1, 0.2]]
    err = OperationalError("stmt", {}, Exception("connection dropped"))

    mock_conn = MagicMock()
    mock_conn.execute.side_effect = [err, err, MagicMock()]
    with patch("app.core.vectorstore.get_embeddings", return_value=mock_embeddings), \
         patch("app.core.vectorstore.engine") as mock_engine:
        mock_engine.begin.return_value.__enter__.return_value = mock_conn
        assert add_documents(docs) == 1
    assert mock_conn.execute.call_count == 3

    mock_conn.execute.reset_mock()
    mock_conn.execute.side_effect = [err, err, err]
    with patch("app.core.vectorstore.get_embeddings", return_value=mock_embeddings), \
         patch("app.core.vectorstore.engine") as mock_engine:
        mock_engine.begin.return_value.__enter__.return_value = mock_conn
        with pytest.raises(OperationalError):
            add_documents(docs)
    assert mock_conn.execute.call_count == 3


def test_ingest_all_flags(tmp_path):
    from langchain.schema import Document
    import scripts.ingest_all as ingest_all

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.pdf").write_bytes(b"%PDF-1.4")
    (data_dir / "b.pdf").write_bytes(b"%PDF-1.4")
    fake_chunk = [Document(page_content="txt", metadata={"total_pages": 2})]

    with patch.object(ingest_all, "ROOT_DIR", tmp_path), \
         patch.object(ingest_all, "ingest_pdf", return_value=fake_chunk) as mock_ingest, \
         patch.object(ingest_all, "source_exists", side_effect=lambda name: name == "a.pdf"), \
         patch.object(ingest_all, "delete_by_source", return_value=0), \
         patch.object(ingest_all, "add_documents", return_value=1) as mock_add:
        rc = ingest_all.main(["--skip-existing"])
        assert rc == 0
        assert mock_ingest.call_count == 1
        assert mock_add.call_count == 1

        mock_ingest.reset_mock()
        rc = ingest_all.main(["--only", "a.pdf"])
        assert rc == 0
        assert mock_ingest.call_count == 1
        assert mock_ingest.call_args[0][0].endswith("a.pdf")


def test_ingest_all_cleans_up_and_continues_on_failure(tmp_path):
    from langchain.schema import Document
    import scripts.ingest_all as ingest_all

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a_fail.pdf").write_bytes(b"%PDF-1.4")
    (data_dir / "b_ok.pdf").write_bytes(b"%PDF-1.4")
    fake_chunk = [Document(page_content="txt", metadata={"total_pages": 2})]

    with patch.object(ingest_all, "ROOT_DIR", tmp_path), \
         patch.object(ingest_all, "ingest_pdf", return_value=fake_chunk), \
         patch.object(ingest_all, "delete_by_source", return_value=0) as mock_delete, \
         patch.object(
             ingest_all,
             "add_documents",
             side_effect=[RuntimeError("db write failed"), 1],
         ) as mock_add:
        rc = ingest_all.main([])

    assert rc == 1
    assert mock_add.call_count == 2
    assert mock_delete.call_args_list == [
        (("a_fail.pdf",),),
        (("a_fail.pdf",),),
        (("b_ok.pdf",),),
    ]


# ── FastAPI endpoint tests ────────────────────────────────────────────────────

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_health_endpoint(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "documents_indexed" in data


def test_query_no_docs_returns_400(client):
    """Query with empty index should return 400."""
    with patch("app.api.query.collection_size", return_value=0):
        resp = client.post("/api/v1/query", json={"query": "What is the dosage?"})
        assert resp.status_code == 400


def test_upload_non_pdf_rejected(client):
    resp = client.post(
        "/api/v1/upload",
        files={"file": ("test.txt", b"some text", "text/plain")},
    )
    assert resp.status_code == 400


def test_query_passes_top_k_to_search(client):
    """request.top_k should propagate from /query -> answer_query -> similarity_search_with_scores."""
    from app.core.rag_chain import answer_query, settings

    with patch("app.api.query.collection_size", return_value=5), \
         patch("app.core.rag_chain.similarity_search_with_scores", return_value=[]) as mock_search, \
         patch("app.core.rag_chain.generate_answer", return_value="ok"):
        resp = client.post("/api/v1/query", json={"query": "What is MIC?", "top_k": 7})
        assert resp.status_code == 200
        mock_search.assert_called_once_with("What is MIC?", k=7)

        mock_search.reset_mock()
        answer_query("What is MIC?")
        mock_search.assert_called_once_with("What is MIC?", k=settings.top_k_docs)


def test_fallback_preserves_json_metadata():
    """Fallback path should keep parsed JSON metadata from 3-tuple results."""
    import json
    from app.core.rag_chain import answer_query

    low_score_rows = [
        (
            "Amoxicillin is a penicillin antibiotic.",
            json.dumps({"source": "who.pdf", "page": 12, "citation": "who.pdf — page 12"}),
            0.25,
        ),
    ]

    with patch("app.core.rag_chain.similarity_search_with_scores", return_value=low_score_rows), \
         patch("app.core.rag_chain.generate_answer", return_value="Answer") as mock_gen:
        resp = answer_query("What is amoxicillin?")

    prompt_sent = mock_gen.call_args[0][0]
    assert "[who.pdf — page 12]" in prompt_sent
    assert "[unknown]" not in prompt_sent
    assert resp.citations[0].source == "who.pdf"
    assert resp.citations[0].page == 12


def test_fallback_confidence_uses_fallback_scores():
    """When no chunk meets threshold, confidence should use fallback chunks' scores."""
    from app.core.rag_chain import answer_query, settings

    low_score_rows = [
        ("chunk 1", {"source": "a.pdf", "page": 1, "citation": "a.pdf — page 1"}, 0.30),
        ("chunk 2", {"source": "a.pdf", "page": 2, "citation": "a.pdf — page 2"}, 0.24),
        ("chunk 3", {"source": "a.pdf", "page": 3, "citation": "a.pdf — page 3"}, 0.10),
    ]

    with patch.object(settings, "confidence_threshold", 0.35), \
         patch("app.core.rag_chain.similarity_search_with_scores", return_value=low_score_rows), \
         patch("app.core.rag_chain.generate_answer", return_value="Answer"):
        resp = answer_query("What is MIC?")

    assert resp.confidence == 0.27
