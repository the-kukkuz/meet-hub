"""Tests for Dual RAG RRF fusion, retrieval modes, Incognito isolation, and API lifecycle."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.models import Base, CalendarEvent, KnowledgeEntity
from app.services.chunker import chunk_meeting_transcript
from app.services.context_retriever import reciprocal_rank_fusion, retrieve_context
from app.services.graph_retriever import get_entity_store, index_entities
from app.services.knowledge_service import sync_meeting_to_knowledge_graph
from app.services.vector_store import (
    add_chunks,
    clear_incognito_vectors,
    get_chunk_store,
)


def _kw_encoder(texts: list[str], is_query: bool = False) -> np.ndarray:
    vocab = ["ssl", "https", "staging", "legal", "beta", "launch", "mobile", "redis", "cache", "bob"]
    vecs = np.zeros((len(texts), len(vocab)), dtype="float32")
    for i, text in enumerate(texts):
        lower = text.lower()
        for j, tok in enumerate(vocab):
            if tok in lower:
                vecs[i, j] = 1.0
        norm = np.linalg.norm(vecs[i])
        if norm > 0:
            vecs[i] /= norm
    return vecs


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


def test_reciprocal_rank_fusion_tags_and_orders():
    chunks = [
        {"chunk_id": "m1_c0", "text": "Bob handles SSL certificates"},
        {"chunk_id": "m1_c1", "text": "Legal sign-off is pending"},
    ]
    triples = [
        {"relation_id": 10, "relation_type": "OWNS", "evidence": "Bob: I will configure SSL."},
        {"relation_id": 11, "relation_type": "BLOCKS", "evidence": "Blocked on legal sign-off."},
    ]
    fused = reciprocal_rank_fusion(
        ranked_lists=[("vector_chunk", chunks), ("kg_triple", triples)],
        k=60,
        limit=4,
    )
    assert len(fused) == 4
    tags = {r["source_tag"] for r in fused}
    assert tags == {"vector_chunk", "kg_triple"}
    assert all("rrf_score" in r and r["rrf_score"] > 0 for r in fused)
    # Rank-1 items from both lists share the top RRF score (1/61)
    assert fused[0]["rrf_score"] == fused[1]["rrf_score"]


def test_retrieve_context_modes_and_incognito_isolation(db_session, tmp_path):
    sess_a = "incog-dual-aaa111"
    sess_b = "incog-dual-bbb222"
    clear_incognito_vectors(sess_a)
    clear_incognito_vectors(sess_b)
    try:
        transcript = (
            "Meeting: Q4 Launch Sync\n"
            "Bob: I will configure the staging SSL certificates.\n"
            "Alice: We decided to ship the mobile beta on October 24.\n"
        )
        report = {
            "meeting_title": "Q4 Launch Sync",
            "summary": "Planned SSL and beta.",
            "decisions": [{"decision": "Ship mobile beta on October 24", "evidence": "Alice: We decided to ship the mobile beta on October 24."}],
            "tasks": [{"title": "Configure staging SSL certificates", "assignee": "Bob", "evidence": "Bob: I will configure the staging SSL certificates."}],
            "blockers": [],
        }
        sync_meeting_to_knowledge_graph(db_session, 1, "Q4 Launch Sync", ["Alice", "Bob"], report)
        db_session.add(CalendarEvent(
            title="Configure staging SSL certificates",
            description="From Q4 Launch Sync",
            date="2026-10-16",
            owner="Bob",
            priority="HIGH",
            source_meeting_id=1,
            status="ACTIVE",
        ))
        db_session.commit()

        # Index chunks and entities into Session A ONLY
        chunk_store_a = get_chunk_store(session_id=sess_a)
        chunk_store_a._encoder = _kw_encoder
        chunks = chunk_meeting_transcript(1, transcript)
        add_chunks(chunks, session_id=sess_a)

        entities = [
            {"id": e.id, "entity_type": e.entity_type, "name": e.name, "description": e.description, "source_meeting_id": e.source_meeting_id}
            for e in db_session.query(KnowledgeEntity).all()
        ]
        index_entities(entities, session_id=sess_a, encoder=_kw_encoder)

        # Mode: vector
        vec_hits = retrieve_context(db_session, "staging ssl", mode="vector", session_id=sess_a, encoder=_kw_encoder)
        assert vec_hits and all(h["source_tag"] == "vector_chunk" for h in vec_hits)

        # Mode: graph
        graph_hits = retrieve_context(db_session, "staging ssl", mode="graph", session_id=sess_a, encoder=_kw_encoder)
        assert graph_hits and all(h["source_tag"] == "kg_triple" for h in graph_hits)

        # Mode: dual fuses vector_chunk + kg_triple + calendar_state
        dual_hits = retrieve_context(db_session, "staging ssl", mode="dual", session_id=sess_a, encoder=_kw_encoder)
        dual_tags = {h["source_tag"] for h in dual_hits}
        assert "vector_chunk" in dual_tags
        assert "kg_triple" in dual_tags
        assert "calendar_state" in dual_tags

        # Session B has empty FAISS collections (zero leakage from Session A)
        assert len(get_chunk_store(session_id=sess_b)) == 0
        assert len(get_entity_store(session_id=sess_b)) == 0
    finally:
        clear_incognito_vectors(sess_a)
        clear_incognito_vectors(sess_b)


def test_api_lifecycle_post_query_delete_incognito(monkeypatch):
    # Force deterministic rule-based fallback so test runs offline with no Groq call
    monkeypatch.setattr("app.main.generate_answer", lambda q, ctx: "")

    headers = {"X-Incognito-Session": "incog-e2e-dual-999"}
    with TestClient(app) as client:
        try:
            # 1. POST /meetings indexes chunks + entities into RAM-only FAISS
            r_save = client.post(
                "/meetings",
                headers=headers,
                json={
                    "title": "Dual RAG Lifecycle Sync",
                    "word_count": 20,
                    "speakers": ["Alice", "Bob"],
                    "transcript": (
                        "Meeting: Dual RAG Lifecycle Sync\n"
                        "Date: 2026-10-12\n"
                        "Bob: I will configure the staging SSL certificates by Friday.\n"
                        "Alice: We decided to ship the mobile beta on October 24.\n"
                    ),
                    "processed_data": {
                        "decisions": [{"text": "Ship the mobile beta on October 24", "priority": "HIGH", "confidence": 0.9}],
                        "action_items": [{"task": "Configure staging SSL certificates", "owner": "Bob", "deadline": "2026-10-16", "priority": "HIGH"}],
                    },
                },
            )
            assert r_save.status_code == 201
            body = r_save.json()
            meeting_id = body["meeting"]["id"]
            assert body["indexed"]["chunks"] >= 1
            assert body["indexed"]["entities"] >= 2

            # 2. POST /meetings/query (mode=dual)
            r_qa = client.post(
                "/meetings/query",
                headers=headers,
                json={"query": "Who handles HTTPS security?", "mode": "dual"},
            )
            assert r_qa.status_code == 200
            qa_data = r_qa.json()
            assert "answer" in qa_data
            assert len(qa_data["sources"]) >= 1

            # 3. POST /knowledge/query (mode=dual)
            r_kqa = client.post(
                "/knowledge/query",
                headers=headers,
                json={"question": "Who handles HTTPS security?", "mode": "dual", "limit": 5},
            )
            assert r_kqa.status_code == 200
            kqa_data = r_kqa.json()
            assert "answer" in kqa_data
            assert len(kqa_data["sources"]) >= 1

            # 4. DELETE /meetings/{id} cleans up chunks & orphaned entity vectors
            r_del = client.delete(f"/meetings/{meeting_id}", headers=headers)
            assert r_del.status_code == 200
            del_data = r_del.json()
            assert del_data["vectors_deleted"]["chunks"] >= 1
            assert del_data["vectors_deleted"]["entities"] >= 1

            # 5. DELETE /session/incognito wipes both DB and vector store
            r_reset = client.delete("/session/incognito", headers=headers)
            assert r_reset.status_code == 200
            assert r_reset.json()["cleared"] is True
        finally:
            clear_incognito_vectors("incog-e2e-dual-999")
