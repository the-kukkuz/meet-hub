"""Knowledge Graph Vector Retriever (GraphRAG).

Embeds ``KnowledgeEntity`` nodes into a dedicated FAISS ``entities`` collection
(persisted under ``data/faiss/`` for normal mode; strictly RAM-only per
``X-Incognito-Session`` for Incognito mode), then performs semantic seed-node
retrieval followed by bounded k-hop BFS traversal over ``KnowledgeRelationship``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import KnowledgeEntity, KnowledgeRelationship
from app.services.vector_store import FaissCollection, get_collection

ENTITY_COLLECTION_NAME = "entities"

# Lower number = higher retrieval priority (high-signal edges ahead of hub edges)
_RELATION_PRIORITY: dict[str, int] = {
    "OWNS": 0,
    "BLOCKS": 0,
    "RESOLVES": 0,
    "CANCELS": 0,
    "ALIAS_OF": 0,
    "SAME_AS": 0,
    "DECIDED_IN": 1,
    "CREATED_IN": 1,
    "RAISED_IN": 1,
    "PARTICIPATED_IN": 2,
    "TOPIC": 2,
}
_DEFAULT_REL_PRIORITY = 1


def _relation_rank(relation_type: str) -> int:
    return _RELATION_PRIORITY.get((relation_type or "").upper(), _DEFAULT_REL_PRIORITY)


def format_entity_text(
    entity_type: str,
    name: str,
    description: Optional[str] = None,
) -> str:
    """Format a KnowledgeEntity node into embedding input text."""
    base = f"[{entity_type}] {name}".strip()
    if description and description.strip():
        return f"{base} — {description.strip()}"
    return base


def get_entity_store(
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> FaissCollection:
    """Return the normal disk-backed or Incognito RAM-only entity FAISS store."""
    return get_collection(
        name=ENTITY_COLLECTION_NAME,
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )


def index_entities(
    entities: list[dict],
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> int:
    """Upsert KnowledgeEntity dicts into the FAISS entity collection.

    Expected keys per dict: ``id`` (or ``entity_id``), ``entity_type`` (or ``type``),
    ``name``, optional ``description``, optional ``source_meeting_id``.
    """
    if not entities:
        return 0

    store = get_entity_store(
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )

    items: list[dict] = []
    texts: list[str] = []
    upsert_ids: set[int] = set()

    for ent in entities:
        ent_id = ent.get("entity_id") if ent.get("entity_id") is not None else ent.get("id")
        ent_type = ent.get("entity_type") or ent.get("type") or ""
        name = ent.get("name") or ""
        if ent_id is None or not name:
            continue
        desc = ent.get("description")
        upsert_ids.add(int(ent_id))
        items.append({
            "entity_id": int(ent_id),
            "entity_type": ent_type,
            "name": name,
            "description": desc,
            "source_meeting_id": ent.get("source_meeting_id"),
        })
        texts.append(format_entity_text(ent_type, name, desc))

    if not items:
        return 0

    # Upsert: drop previous vectors for the same entity IDs before adding
    store.delete_where(lambda meta: meta.get("entity_id") in upsert_ids)
    return store.add(items=items, texts=texts)


def delete_entity_vectors(
    entity_ids: list[int] | set[int],
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> int:
    """Remove entity vectors matching any ID in ``entity_ids``."""
    id_set = {int(eid) for eid in entity_ids}
    if not id_set:
        return 0
    store = get_entity_store(
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )
    return store.delete_where(lambda meta: meta.get("entity_id") in id_set)


def delete_meeting_entity_vectors(
    meeting_id: int,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> int:
    """Remove entity vectors whose ``source_meeting_id`` matches ``meeting_id``."""
    store = get_entity_store(
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )
    return store.delete_where(lambda meta: meta.get("source_meeting_id") == meeting_id)


def search_seed_entities(
    query: str,
    top_k: int = 5,
    entity_types: Optional[set[str] | list[str]] = None,
    meeting_id: Optional[int] = None,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> list[dict]:
    """Retrieve semantically closest KnowledgeEntity seed nodes."""
    store = get_entity_store(
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )
    allowed_types = {t.upper() for t in entity_types} if entity_types else None

    def _filter(meta: dict) -> bool:
        if allowed_types and str(meta.get("entity_type", "")).upper() not in allowed_types:
            return False
        if meeting_id is not None and meta.get("source_meeting_id") != meeting_id:
            return False
        return True

    filter_fn = _filter if (allowed_types or meeting_id is not None) else None
    return store.search(query=query, top_k=top_k, filter_fn=filter_fn)


def retrieve_graph_facts(
    db: Session,
    query: str,
    max_seeds: int = 5,
    max_hops: int = 2,
    max_facts: int = 25,
    max_hub_edges: int = 6,
    relation_types: Optional[set[str] | list[str]] = None,
    meeting_id: Optional[int] = None,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> list[dict]:
    """Semantic seed-node lookup followed by bounded k-hop BFS traversal.

    Prioritizes high-signal edges (OWNS, BLOCKS, RESOLVES, CANCELS, ALIAS_OF)
    ahead of structural MEETING hub edges (PARTICIPATED_IN, TOPIC), and caps
    expansion per MEETING hub via ``max_hub_edges``.

    Falls back to keyword ``get_knowledge_facts_for_query`` when the FAISS
    entity index is empty (e.g. unindexed legacy databases).
    """
    if not query or not query.strip():
        return []

    seeds = search_seed_entities(
        query=query,
        top_k=max_seeds,
        meeting_id=meeting_id,
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )

    if not seeds:
        # Clean fallback when entity index hasn't been populated yet
        from app.services.knowledge_service import get_knowledge_facts_for_query

        fallback_facts = get_knowledge_facts_for_query(
            db, query, max_entities=max_seeds
        )
        for fact in fallback_facts:
            fact.setdefault("hop", 1)
            fact.setdefault("seed_score", 0.0)
        return fallback_facts[:max_facts]

    allowed_rels = {r.upper() for r in relation_types} if relation_types else None
    max_hops = max(1, min(int(max_hops), 4))
    max_hub_edges = max(1, int(max_hub_edges))

    # BFS over KnowledgeRelationship starting from semantic seed entities
    visited_nodes: dict[int, tuple[int, float]] = {}
    node_types: dict[int, str] = {}
    queue: deque[tuple[int, int, float]] = deque()
    for seed in seeds:
        eid = int(seed["entity_id"])
        score = float(seed.get("score", 0.0))
        node_types[eid] = str(seed.get("entity_type") or "").upper()
        if eid not in visited_nodes or score > visited_nodes[eid][1]:
            visited_nodes[eid] = (0, score)
            queue.append((eid, 0, score))

    collected_rels: dict[int, tuple[KnowledgeRelationship, int, float]] = {}

    while queue and len(collected_rels) < max_facts:
        current_id, hop, seed_score = queue.popleft()
        if hop >= max_hops:
            continue

        current_type = node_types.get(current_id)
        if not current_type:
            current_entity = db.get(KnowledgeEntity, current_id)
            current_type = (current_entity.entity_type if current_entity else "").upper()
            node_types[current_id] = current_type

        rel_stmt = select(KnowledgeRelationship).where(
            or_(
                KnowledgeRelationship.source_id == current_id,
                KnowledgeRelationship.target_id == current_id,
            )
        )
        if allowed_rels:
            rel_stmt = rel_stmt.where(KnowledgeRelationship.relation_type.in_(allowed_rels))
        if meeting_id is not None:
            rel_stmt = rel_stmt.where(KnowledgeRelationship.source_meeting_id == meeting_id)

        rels = list(db.execute(rel_stmt).scalars().all())
        # Rank high-signal edges ahead of hub/structural edges before applying caps
        rels.sort(key=lambda r: (_relation_rank(r.relation_type), r.id))

        if current_type == "MEETING":
            rels = rels[:max_hub_edges]

        for rel in rels:
            edge_hop = hop + 1
            existing = collected_rels.get(rel.id)
            if existing is None or edge_hop < existing[1] or (
                edge_hop == existing[1] and seed_score > existing[2]
            ):
                collected_rels[rel.id] = (rel, edge_hop, seed_score)

            neighbor_id = rel.target_id if rel.source_id == current_id else rel.source_id
            if neighbor_id not in visited_nodes and edge_hop < max_hops:
                visited_nodes[neighbor_id] = (edge_hop, seed_score)
                queue.append((neighbor_id, edge_hop, seed_score))

            if len(collected_rels) >= max_facts:
                break

    if not collected_rels:
        return []

    entity_ids = set()
    for rel, _, _ in collected_rels.values():
        entity_ids.add(rel.source_id)
        entity_ids.add(rel.target_id)

    entity_map = {
        e.id: e
        for e in db.execute(
            select(KnowledgeEntity).where(KnowledgeEntity.id.in_(entity_ids))
        ).scalars().all()
    }

    facts: list[dict] = []
    for rel, hop, seed_score in collected_rels.values():
        src = entity_map.get(rel.source_id)
        tgt = entity_map.get(rel.target_id)
        if not src or not tgt:
            continue
        facts.append({
            "relation_id": rel.id,
            "source": {"id": src.id, "type": src.entity_type, "name": src.name},
            "relation_type": rel.relation_type,
            "target": {"id": tgt.id, "type": tgt.entity_type, "name": tgt.name},
            "evidence": rel.evidence,
            "source_meeting_id": rel.source_meeting_id,
            "hop": hop,
            "seed_score": round(seed_score, 4),
        })

    facts.sort(key=lambda f: (_relation_rank(f["relation_type"]), f["hop"], -f["seed_score"]))
    return facts[:max_facts]
