"""Tests for confidence-weighted hybrid entity resolution and guardrails."""

import json

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models import Base, KnowledgeEntity, KnowledgeRelationship
from app.services.graph_retriever import index_entities
from app.services.knowledge_service import (
    get_resolution_thresholds,
    resolve_entity_hybrid,
)
from app.services.vector_store import clear_incognito_vectors


def _make_fixed_encoder(mapping: dict[str, list[float]]):
    def _encode(texts: list[str], is_query: bool = False) -> np.ndarray:
        vecs = []
        for t in texts:
            matched = None
            for key, vec in mapping.items():
                if key.lower() in t.lower():
                    matched = np.asarray(vec, dtype="float32")
                    break
            if matched is None:
                matched = np.asarray([0.0, 0.0, 0.0, 1.0], dtype="float32")
            norm = np.linalg.norm(matched)
            vecs.append(matched / norm if norm > 0 else matched)
        return np.vstack(vecs).astype("float32")

    return _encode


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


def test_default_thresholds_match_approved_spec():
    task_cfg = get_resolution_thresholds("TASK")
    assert task_cfg["auto_merge"] == 0.90
    assert task_cfg["alias_min"] == 0.78

    meeting_cfg = get_resolution_thresholds("MEETING")
    assert meeting_cfg["auto_merge"] > 1.0


def test_auto_merge_records_reversible_alias_provenance(db_session):
    sess = "incog-hyb-merge-111"
    clear_incognito_vectors(sess)
    # Cosine similarity between [1, 0, 0, 0] and [0.95, 0.3122, 0, 0] ≈ 0.95 (>= 0.90)
    enc = _make_fixed_encoder({
        "Draft the migration plan": [1.0, 0.0, 0.0, 0.0],
        "Write the database migration plan": [0.95, 0.3122, 0.0, 0.0],
    })
    try:
        e1 = KnowledgeEntity(
            entity_type="TASK",
            name="Draft the migration plan",
            canonical_name="draft the migration plan",
            source_meeting_id=1,
            metadata_json="{}",
        )
        db_session.add(e1)
        db_session.flush()
        index_entities(
            [{"id": e1.id, "entity_type": "TASK", "name": e1.name, "source_meeting_id": 1}],
            session_id=sess,
            encoder=enc,
        )

        res = resolve_entity_hybrid(
            db=db_session,
            entity_type="TASK",
            name="Write the database migration plan",
            source_meeting_id=2,
            session_id=sess,
            encoder=enc,
        )
        assert res["action"] == "auto_merged"
        assert res["created"] is False
        assert res["entity"].id == e1.id

        meta = json.loads(res["entity"].metadata_json)
        assert len(meta["aliases"]) == 1
        assert meta["aliases"][0]["name"] == "Write the database migration plan"
        assert meta["aliases"][0]["source_meeting_id"] == 2
        assert meta["aliases"][0]["method"] == "hybrid_auto_merge"
    finally:
        clear_incognito_vectors(sess)


def test_ambiguous_band_links_with_alias_of_edge(db_session):
    sess = "incog-hyb-alias-222"
    clear_incognito_vectors(sess)
    # Cosine similarity ≈ 0.84 (inside 0.78–0.90 band)
    enc = _make_fixed_encoder({
        "Configure staging SSL certificates": [1.0, 0.0, 0.0, 0.0],
        "Update server TLS setup": [0.84, 0.5426, 0.0, 0.0],
    })
    try:
        e1 = KnowledgeEntity(
            entity_type="TASK",
            name="Configure staging SSL certificates",
            canonical_name="configure staging ssl certificates",
            source_meeting_id=1,
            metadata_json="{}",
        )
        db_session.add(e1)
        db_session.flush()
        index_entities(
            [{"id": e1.id, "entity_type": "TASK", "name": e1.name, "source_meeting_id": 1}],
            session_id=sess,
            encoder=enc,
        )

        res = resolve_entity_hybrid(
            db=db_session,
            entity_type="TASK",
            name="Update server TLS setup",
            source_meeting_id=2,
            session_id=sess,
            encoder=enc,
        )
        assert res["action"] == "alias_linked"
        assert res["created"] is True
        assert res["entity"].id != e1.id

        edges = db_session.query(KnowledgeRelationship).filter_by(relation_type="ALIAS_OF").all()
        assert len(edges) == 1
        assert edges[0].source_id == res["entity"].id
        assert edges[0].target_id == e1.id
        assert "confidence=" in (edges[0].evidence or "")
    finally:
        clear_incognito_vectors(sess)


def test_guardrail_blocks_auto_merge_on_date_number_or_negation_mismatch(db_session):
    sess = "incog-hyb-guard-333"
    clear_incognito_vectors(sess)
    enc = _make_fixed_encoder({
        "Ship mobile beta": [1.0, 0.0, 0.0, 0.0],
    })
    try:
        e1 = KnowledgeEntity(
            entity_type="DECISION",
            name="Ship mobile beta on 2026-10-24",
            canonical_name="ship mobile beta on 2026-10-24",
            source_meeting_id=1,
            metadata_json="{}",
        )
        db_session.add(e1)
        db_session.flush()
        index_entities(
            [{"id": e1.id, "entity_type": "DECISION", "name": e1.name, "source_meeting_id": 1}],
            session_id=sess,
            encoder=enc,
        )

        # Date mismatch must NOT auto-merge even at cosine 1.0
        res_date = resolve_entity_hybrid(
            db=db_session,
            entity_type="DECISION",
            name="Ship mobile beta on 2026-10-30",
            source_meeting_id=2,
            session_id=sess,
            encoder=enc,
        )
        assert res_date["action"] == "alias_linked_guardrail"
        assert res_date["blocked_reason"] == "date_mismatch"
        assert res_date["entity"].id != e1.id

        # Negation mismatch must NOT auto-merge even at cosine 1.0
        res_neg = resolve_entity_hybrid(
            db=db_session,
            entity_type="DECISION",
            name="Delay ship mobile beta on 2026-10-24",
            source_meeting_id=3,
            session_id=sess,
            encoder=enc,
        )
        assert res_neg["action"] == "alias_linked_guardrail"
        assert res_neg["blocked_reason"] == "negation_mismatch"
        assert res_neg["entity"].id != e1.id
    finally:
        clear_incognito_vectors(sess)


def test_same_type_guard_prevents_cross_type_merge(db_session):
    sess = "incog-hyb-type-444"
    clear_incognito_vectors(sess)
    enc = _make_fixed_encoder({
        "Security": [1.0, 0.0, 0.0, 0.0],
    })
    try:
        e1 = KnowledgeEntity(
            entity_type="TOPIC",
            name="Security",
            canonical_name="security",
            source_meeting_id=1,
            metadata_json="{}",
        )
        db_session.add(e1)
        db_session.flush()
        index_entities(
            [{"id": e1.id, "entity_type": "TOPIC", "name": e1.name, "source_meeting_id": 1}],
            session_id=sess,
            encoder=enc,
        )

        res = resolve_entity_hybrid(
            db=db_session,
            entity_type="TASK",
            name="Security",
            source_meeting_id=2,
            session_id=sess,
            encoder=enc,
        )
        assert res["action"] == "created"
        assert res["entity"].id != e1.id
    finally:
        clear_incognito_vectors(sess)
