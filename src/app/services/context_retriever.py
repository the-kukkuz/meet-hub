"""Dual RAG context retriever combining Vector RAG, GraphRAG, and Calendar state.

Supports four retrieval modes via ``mode`` (for Phase 3 ablation comparisons):
- ``"keyword"``: legacy keyword-overlap baseline over stored records
- ``"vector"``: Standard Vector RAG (speaker-turn chunks via FAISS + bge-small-en-v1.5)
- ``"graph"``: Knowledge Graph Vector RAG (semantic seed lookup + bounded k-hop BFS)
- ``"dual"`` (default): Reciprocal Rank Fusion (RRF) of Vector RAG + GraphRAG,
  supplemented with matching ``CalendarEvent`` status records.

All FAISS calls respect ``session_id`` so Incognito Mode stays strictly RAM-only
and isolated from normal-mode indices under ``data/faiss/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import CalendarEvent, Meeting
from app.services.graph_retriever import retrieve_graph_facts
from app.services.knowledge_service import get_knowledge_facts_for_query
from app.services.vector_store import search_chunks

STOP_WORDS = {
    "what", "who", "when", "where", "why",
    "how", "the", "is", "are", "was", "were",
    "and", "for", "from", "with", "has",
    "have", "been", "about", "tell", "me",
    "all", "show", "give", "which",
}

DEFAULT_RRF_K = 60


def get_keywords(query: str) -> set[str]:
    return {
        word for word in re.findall(r"\w+", (query or "").lower())
        if word not in STOP_WORDS and len(word) > 2
    }


def _item_fusion_key(source_tag: str, item: dict) -> str:
    if source_tag == "vector_chunk":
        return f"chunk:{item.get('chunk_id') or (item.get('meeting_id'), item.get('start_char'))}"
    if source_tag == "kg_triple":
        return f"rel:{item.get('relation_id')}"
    if source_tag == "calendar_state":
        return f"cal:{item.get('calendar_event_id') or item.get('title')}"
    return f"{source_tag}:{json.dumps(item, sort_keys=True, default=str)[:120]}"


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict]]],
    k: int = DEFAULT_RRF_K,
    limit: int = 10,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Each tuple in ``ranked_lists`` is ``(source_tag, items)``.
    Every returned item includes ``source_tag`` and ``rrf_score``.
    """
    scores: dict[str, float] = {}
    records: dict[str, dict] = {}

    for source_tag, items in ranked_lists:
        for rank, raw_item in enumerate(items, start=1):
            key = _item_fusion_key(source_tag, raw_item)
            scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in records:
                record = dict(raw_item)
                record["source_tag"] = source_tag
                if source_tag == "vector_chunk":
                    record.setdefault("type", "vector_chunk")
                elif source_tag == "kg_triple":
                    record.setdefault("type", "knowledge_graph")
                elif source_tag == "calendar_state":
                    record.setdefault("type", "calendar_event")
                records[key] = record

    ordered_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    fused: list[dict] = []
    for key in ordered_keys[:limit]:
        rec = records[key]
        rec["rrf_score"] = round(scores[key], 6)
        fused.append(rec)
    return fused


def _retrieve_calendar_state(
    db: Session,
    keywords: set[str],
    meeting_id: Optional[int] = None,
    limit: int = 4,
) -> list[dict]:
    """Fetch matching CalendarEvent status records without dumping the entire table."""
    stmt = select(CalendarEvent).order_by(CalendarEvent.created_at.desc())
    if meeting_id is not None:
        stmt = stmt.where(CalendarEvent.source_meeting_id == meeting_id)
    events = list(db.scalars(stmt.limit(30)).all())

    scored: list[tuple[int, dict]] = []
    for event in events:
        rec = {
            "type": "calendar_event",
            "source_tag": "calendar_state",
            "calendar_event_id": event.id,
            "meeting_id": event.source_meeting_id,
            "title": event.title,
            "description": event.description,
            "owner": event.owner,
            "deadline": event.date,
            "priority": event.priority,
            "status": event.status,
            "resolution_reason": event.resolution_reason,
        }
        haystack = f"{event.title} {event.description or ''} {event.owner or ''} {event.status}".lower()
        score = sum(1 for w in keywords if w in haystack) if keywords else 1
        if score > 0:
            scored.append((score, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [rec for _, rec in scored[:limit]]


def _retrieve_keyword_context(
    db: Session,
    query: str,
    limit: int = 10,
    meeting_id: Optional[int] = None,
) -> list[dict]:
    """Legacy keyword-overlap retrieval kept for baseline/fallback mode."""
    keywords = get_keywords(query)
    records: list[dict] = []

    m_stmt = select(Meeting).order_by(Meeting.date.desc())
    if meeting_id is not None:
        m_stmt = m_stmt.where(Meeting.id == meeting_id)
    for meeting in db.scalars(m_stmt).all():
        records.append({
            "type": "meeting",
            "source_tag": "keyword_meeting",
            "meeting_id": meeting.id,
            "title": meeting.title,
            "date": str(meeting.date),
            "speakers": meeting.speakers,
            "transcript": meeting.transcript,
            "processed_data": meeting.processed_data,
        })

    e_stmt = select(CalendarEvent).order_by(CalendarEvent.created_at.desc())
    if meeting_id is not None:
        e_stmt = e_stmt.where(CalendarEvent.source_meeting_id == meeting_id)
    for event in db.scalars(e_stmt).all():
        records.append({
            "type": "calendar_event",
            "source_tag": "calendar_state",
            "calendar_event_id": event.id,
            "meeting_id": event.source_meeting_id,
            "title": event.title,
            "description": event.description,
            "owner": event.owner,
            "deadline": event.date,
            "priority": event.priority,
            "status": event.status,
            "resolution_reason": event.resolution_reason,
        })

    for fact in get_knowledge_facts_for_query(db, query):
        records.append({
            "type": "knowledge_graph",
            "source_tag": "kg_triple",
            **fact,
        })

    ranked: list[tuple[int, dict]] = []
    for record in records:
        text = json.dumps(record, default=str).lower()
        score = sum(word in text for word in keywords)
        if score > 0:
            ranked.append((score, record))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if ranked:
        return [record for _, record in ranked[:limit]]
    return records[:limit]


def retrieve_context(
    db: Session,
    query: str,
    limit: int = 10,
    mode: str = "dual",
    meeting_id: Optional[int] = None,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable] = None,
) -> list[dict]:
    """Retrieve grounded context according to ``mode`` (keyword | vector | graph | dual)."""
    active_mode = (mode or "dual").strip().lower()
    if active_mode == "keyword":
        return _retrieve_keyword_context(db, query, limit=limit, meeting_id=meeting_id)

    if active_mode == "vector":
        chunk_hits = search_chunks(
            query=query,
            top_k=limit,
            meeting_id=meeting_id,
            session_id=session_id,
            persist_dir=persist_dir,
        )
        return [
            {**hit, "type": "vector_chunk", "source_tag": "vector_chunk"}
            for hit in chunk_hits
        ]

    if active_mode == "graph":
        graph_hits = retrieve_graph_facts(
            db=db,
            query=query,
            max_seeds=5,
            max_hops=2,
            max_facts=max(limit, 10),
            meeting_id=meeting_id,
            session_id=session_id,
            persist_dir=persist_dir,
            encoder=encoder,
        )
        return [
            {**hit, "type": "knowledge_graph", "source_tag": "kg_triple"}
            for hit in graph_hits
        ]

    # Default: Dual RAG with Reciprocal Rank Fusion (Vector RAG + GraphRAG)
    chunk_hits = search_chunks(
        query=query,
        top_k=limit,
        meeting_id=meeting_id,
        session_id=session_id,
        persist_dir=persist_dir,
    )
    graph_hits = retrieve_graph_facts(
        db=db,
        query=query,
        max_seeds=5,
        max_hops=2,
        max_facts=max(limit * 2, 12),
        meeting_id=meeting_id,
        session_id=session_id,
        persist_dir=persist_dir,
        encoder=encoder,
    )

    if not chunk_hits and not graph_hits:
        # Automatic fallback only when both vector and entity indices are empty
        return _retrieve_keyword_context(db, query, limit=limit, meeting_id=meeting_id)

    fused = reciprocal_rank_fusion(
        ranked_lists=[
            ("vector_chunk", chunk_hits),
            ("kg_triple", graph_hits),
        ],
        k=DEFAULT_RRF_K,
        limit=limit,
    )

    # Supplement with bounded matching CalendarEvent status context
    calendar_hits = _retrieve_calendar_state(
        db=db,
        keywords=get_keywords(query),
        meeting_id=meeting_id,
        limit=3,
    )
    if calendar_hits:
        existing_keys = {_item_fusion_key(r.get("source_tag", ""), r) for r in fused}
        for cal in calendar_hits:
            ck = _item_fusion_key("calendar_state", cal)
            if ck not in existing_keys:
                fused.append(cal)
                existing_keys.add(ck)

    return fused
