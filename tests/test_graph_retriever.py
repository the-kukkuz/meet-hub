"""Tests for GraphRAG entity embeddings, k-hop traversal, and BLOCKS/TOPIC edges."""

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models import Base, KnowledgeEntity
from app.services.graph_retriever import (
    delete_entity_vectors,
    get_entity_store,
    index_entities,
    retrieve_graph_facts,
    search_seed_entities,
)
from app.services.knowledge_service import (
    get_connected_knowledge,
    list_knowledge_entities,
    sync_meeting_to_knowledge_graph,
)
from app.services.vector_store import clear_incognito_vectors


def _kw_encoder(texts: list[str], is_query: bool = False) -> np.ndarray:
    vocab = ["ssl", "staging", "legal", "beta", "launch", "mobile", "bob", "alice", "priya", "security"]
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


def test_sync_creates_blocks_and_topic_edges(db_session):
    report = {
        "meeting_title": "Q4 Launch Sync",
        "summary": "Discussed launch blocker.",
        "decisions": [
            {
                "decision": "Ship the mobile beta on October 24",
                "evidence": "Alice: We decided to ship the mobile beta on October 24.",
            }
        ],
        "tasks": [
            {
                "title": "Configure staging SSL certificates",
                "assignee": "Bob",
                "evidence": "Bob: I will configure staging SSL certificates.",
            }
        ],
        "blockers": [
            {
                "issue": "Mobile beta launch is blocked on legal sign-off",
                "evidence": "Priya: Mobile beta launch is blocked on legal sign-off.",
            }
        ],
    }

    sync_meeting_to_knowledge_graph(
        db=db_session,
        meeting_id=1,
        meeting_title="Q4 Launch Sync",
        speakers=["Alice", "Bob", "Priya"],
        structured_report=report,
        topics=["Mobile Beta", "Security"],
    )

    blockers = list_knowledge_entities(db_session, entity_type="BLOCKER")
    assert len(blockers) == 1
    blocker_graph = get_connected_knowledge(db_session, blockers[0]["id"])
    assert any(c["relation_type"] == "BLOCKS" for c in blocker_graph["connections"])

    topics = list_knowledge_entities(db_session, entity_type="TOPIC")
    assert {t["name"] for t in topics} == {"Mobile Beta", "Security"}


def test_graph_retriever_upsert_filter_and_khop_bfs(db_session):
    sess = "incog-graph-test-111"
    clear_incognito_vectors(sess)
    try:
        report = {
            "meeting_title": "Q4 Launch Sync",
            "summary": "Synced SSL and mobile beta.",
            "decisions": [
                {
                    "decision": "Ship mobile beta on October 24",
                    "evidence": "Alice: We decided to ship mobile beta on October 24.",
                }
            ],
            "tasks": [
                {
                    "title": "Configure staging SSL certificates",
                    "assignee": "Bob",
                    "evidence": "Bob: I will configure staging SSL certificates.",
                }
            ],
            "blockers": [],
        }
        sync_meeting_to_knowledge_graph(
            db=db_session,
            meeting_id=1,
            meeting_title="Q4 Launch Sync",
            speakers=["Alice", "Bob"],
            structured_report=report,
        )

        entities = [
            {
                "id": e.id,
                "entity_type": e.entity_type,
                "name": e.name,
                "description": e.description,
                "source_meeting_id": e.source_meeting_id,
            }
            for e in db_session.query(KnowledgeEntity).all()
        ]
        index_entities(entities, session_id=sess, encoder=_kw_encoder)
        # Re-indexing must upsert (no duplicate vectors)
        index_entities(entities, session_id=sess, encoder=_kw_encoder)
        store = get_entity_store(session_id=sess, encoder=_kw_encoder)
        assert len(store) == len(entities)

        # Filtered seed search
        task_seeds = search_seed_entities(
            "ssl staging",
            top_k=3,
            entity_types={"TASK"},
            session_id=sess,
            encoder=_kw_encoder,
        )
        assert len(task_seeds) == 1
        assert task_seeds[0]["entity_type"] == "TASK"

        # 1-hop vs 2-hop traversal from SSL task reaches MEETING (1 hop) and DECISION (2 hops)
        facts_1 = retrieve_graph_facts(
            db=db_session,
            query="staging ssl",
            max_seeds=1,
            max_hops=1,
            session_id=sess,
            encoder=_kw_encoder,
        )
        facts_2 = retrieve_graph_facts(
            db=db_session,
            query="staging ssl",
            max_seeds=1,
            max_hops=2,
            session_id=sess,
            encoder=_kw_encoder,
        )
        rels_1 = {f["relation_type"] for f in facts_1}
        rels_2 = {f["relation_type"] for f in facts_2}
        assert "OWNS" in rels_1
        assert "CREATED_IN" in rels_1
        assert "DECIDED_IN" in rels_2
        assert len(facts_2) >= len(facts_1)

        # relation_types filter
        owns_only = retrieve_graph_facts(
            db=db_session,
            query="staging ssl",
            max_seeds=1,
            max_hops=2,
            relation_types={"OWNS"},
            session_id=sess,
            encoder=_kw_encoder,
        )
        assert owns_only and all(f["relation_type"] == "OWNS" for f in owns_only)

        # Delete vector helper
        removed = delete_entity_vectors([entities[0]["id"]], session_id=sess, encoder=_kw_encoder)
        assert removed == 1
    finally:
        clear_incognito_vectors(sess)


def test_graph_retriever_bge_small_semantic_seed():
    sess = "incog-graph-bge-222"
    clear_incognito_vectors(sess)
    try:
        index_entities(
            [
                {
                    "id": 101,
                    "entity_type": "TASK",
                    "name": "Configure staging SSL certificates",
                    "description": "Set up TLS certs for the staging server.",
                    "source_meeting_id": 1,
                },
                {
                    "id": 102,
                    "entity_type": "DECISION",
                    "name": "Defer dark mode to next quarter",
                    "description": "UI theme postponed.",
                    "source_meeting_id": 1,
                },
            ],
            session_id=sess,
        )
        seeds = search_seed_entities("Who handles HTTPS security?", top_k=1, session_id=sess)
        assert len(seeds) == 1
        assert seeds[0]["entity_id"] == 101
    finally:
        clear_incognito_vectors(sess)


def test_graph_retriever_prioritizes_high_signal_edges_and_caps_meeting_hub(db_session):
    sess = "incog-graph-hub-333"
    clear_incognito_vectors(sess)
    try:
        # Large meeting with 8 speakers + decisions + tasks + blocker
        speakers = [f"Speaker{i}" for i in range(8)]
        report = {
            "meeting_title": "Big All-Hands Sync",
            "summary": "Large meeting.",
            "decisions": [
                {
                    "decision": "Ship mobile beta on October 24",
                    "evidence": "Speaker0: We decided to ship mobile beta on October 24.",
                }
            ],
            "tasks": [
                {
                    "title": "Configure staging SSL certificates",
                    "assignee": "Speaker1",
                    "evidence": "Speaker1: I will configure staging SSL certificates.",
                }
            ],
            "blockers": [
                {
                    "issue": "Mobile beta launch is blocked on legal sign-off",
                    "evidence": "Speaker2: Mobile beta launch is blocked on legal sign-off.",
                }
            ],
        }
        sync_meeting_to_knowledge_graph(
            db=db_session,
            meeting_id=1,
            meeting_title="Big All-Hands Sync",
            speakers=speakers,
            structured_report=report,
            topics=["Security", "Mobile Beta"],
        )

        entities = [
            {
                "id": e.id,
                "entity_type": e.entity_type,
                "name": e.name,
                "description": e.description,
                "source_meeting_id": e.source_meeting_id,
            }
            for e in db_session.query(KnowledgeEntity).all()
        ]
        index_entities(entities, session_id=sess, encoder=_kw_encoder)

        # Expanding from the MEETING hub directly should cap at max_hub_edges=6
        # and exclude lower-priority PARTICIPATED_IN/TOPIC edges in favor of DECIDED_IN/CREATED_IN/RAISED_IN
        hub_facts = retrieve_graph_facts(
            db=db_session,
            query="staging ssl beta launch",
            max_seeds=1,
            max_hops=1,
            max_hub_edges=6,
            session_id=sess,
            encoder=_kw_encoder,
        )
        # Verify high-signal edges appear before structural/hub edges when default max_seeds=5
        full_facts = retrieve_graph_facts(
            db=db_session,
            query="staging ssl beta launch",
            max_seeds=5,
            max_hops=2,
            max_hub_edges=6,
            session_id=sess,
            encoder=_kw_encoder,
        )
        rels = [f["relation_type"] for f in full_facts]
        assert "OWNS" in rels
        assert "BLOCKS" in rels
        # First returned facts should be high-signal (priority 0)
        assert full_facts[0]["relation_type"] in {"OWNS", "BLOCKS", "RESOLVES", "CANCELS", "ALIAS_OF", "SAME_AS"}
        # Meeting hub expansion itself must never exceed max_hub_edges
        meeting_hub_edges = [f for f in full_facts if f["hop"] == 1 and (f["source"]["type"] == "MEETING" or f["target"]["type"] == "MEETING")]
        assert len(hub_facts) <= 6
        assert len(meeting_hub_edges) <= 6
    finally:
        clear_incognito_vectors(sess)
