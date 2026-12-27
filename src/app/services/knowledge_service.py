"""Knowledge Graph & Relationship Service.

Extracts typed entities and directed relationships with verbatim evidence from meeting data,
populating the relational knowledge layer (KnowledgeEntity and KnowledgeRelationship).
"""

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional
from sqlalchemy.orm import Session
from sqlalchemy import select, func, or_, delete

from app.models import KnowledgeEntity, KnowledgeRelationship, Meeting


# Configurable per-entity-type hybrid resolution thresholds
# (locked for BAAI/bge-small-en-v1.5; MEETING uses exact match only)
DEFAULT_RESOLUTION_THRESHOLDS: dict[str, dict[str, float]] = {
    "TASK": {"auto_merge": 0.90, "alias_min": 0.78},
    "DECISION": {"auto_merge": 0.90, "alias_min": 0.78},
    "BLOCKER": {"auto_merge": 0.90, "alias_min": 0.78},
    "TOPIC": {"auto_merge": 0.90, "alias_min": 0.78},
    "PERSON": {"auto_merge": 0.90, "alias_min": 0.78},
    "MEETING": {"auto_merge": 1.01, "alias_min": 1.01},  # exact canonical match only
}

_NEGATION_TOKENS = frozenset({
    "not", "no", "never", "neither", "none", "without", "cannot", "can't",
    "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
    "cancel", "cancelled", "canceled", "delay", "delayed", "defer", "deferred",
    "postpone", "postponed", "reject", "rejected", "drop", "dropped", "blocked",
})

_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|today|tomorrow|q[1-4])\b",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def get_resolution_thresholds(entity_type: str) -> dict[str, float]:
    """Return configurable (auto_merge, alias_min) thresholds for ``entity_type``."""
    return dict(
        DEFAULT_RESOLUTION_THRESHOLDS.get(
            (entity_type or "").upper(),
            {"auto_merge": 0.90, "alias_min": 0.78},
        )
    )


def _extract_guardrail_signature(text: str) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Extract (numbers, dates, negation_tokens) used to block unsafe auto-merges."""
    lower = (text or "").lower()
    numbers = frozenset(_NUMBER_RE.findall(lower))
    dates = frozenset(m.group(0).lower() for m in _DATE_RE.finditer(lower))
    words = re.findall(r"[a-z']+", lower)
    negations = frozenset(w for w in words if w in _NEGATION_TOKENS)
    return numbers, dates, negations


def _guardrails_allow_merge(text_a: str, text_b: str) -> tuple[bool, Optional[str]]:
    """Block auto-merge when key numbers, dates, or negation polarity differ."""
    nums_a, dates_a, negs_a = _extract_guardrail_signature(text_a)
    nums_b, dates_b, negs_b = _extract_guardrail_signature(text_b)

    if dates_a != dates_b:
        return False, "date_mismatch"
    if nums_a != nums_b:
        return False, "number_mismatch"
    if negs_a != negs_b:
        return False, "negation_mismatch"
    return True, None


def _record_alias_provenance(
    entity: KnowledgeEntity,
    mention: str,
    source_meeting_id: Optional[int],
    score: float,
    lexical_score: float,
    semantic_score: float,
    method: str,
) -> None:
    """Append original surface mention to metadata_json['aliases'] for reversibility."""
    try:
        meta = json.loads(entity.metadata_json or "{}")
    except (json.JSONDecodeError, TypeError):
        meta = {}
    aliases = meta.get("aliases")
    if not isinstance(aliases, list):
        aliases = []

    norm_mention = normalize_name(mention)
    already_recorded = any(
        normalize_name(a.get("name", "")) == norm_mention
        and a.get("source_meeting_id") == source_meeting_id
        for a in aliases
        if isinstance(a, dict)
    )
    if not already_recorded and norm_mention != entity.canonical_name:
        aliases.append({
            "name": mention.strip(),
            "source_meeting_id": source_meeting_id,
            "score": round(float(score), 4),
            "lexical": round(float(lexical_score), 4),
            "semantic": round(float(semantic_score), 4),
            "method": method,
        })
        meta["aliases"] = aliases
        entity.metadata_json = json.dumps(meta)


def resolve_entity_hybrid(
    db: Session,
    entity_type: str,
    name: str,
    source_meeting_id: Optional[int] = None,
    description: Optional[str] = None,
    metadata: Optional[dict] = None,
    thresholds: Optional[dict[str, float]] = None,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable] = None,
) -> dict:
    """Multi-stage same-type entity resolution with reversible provenance.

    Stages:
    1. Exact canonical_name match (same entity_type).
    2. Semantic candidate lookup via FAISS entity index (same entity_type) +
       lexical Jaccard similarity.
    3. Decision:
       - ``>= auto_merge`` (default 0.90) AND guardrails pass → merge into existing
         entity, recording the original mention in ``metadata_json['aliases']``.
       - ``>= auto_merge`` BUT guardrails block (number/date/negation mismatch) →
         create new entity and link with ``ALIAS_OF`` noting ``merge_blocked:<reason>``.
       - ``alias_min <= score < auto_merge`` (default 0.78–0.90) → create new entity
         and link with ``ALIAS_OF`` edge storing confidence score.
       - Otherwise → create standalone new entity.

    Returns ``{"entity": KnowledgeEntity, "created": bool, "action": str,
    "matched_entity_id": int | None, "score": float | None, "blocked_reason": str | None}``.
    """
    etype = (entity_type or "").upper()
    canon = normalize_name(name)
    cfg = thresholds or get_resolution_thresholds(etype)
    auto_merge_th = float(cfg.get("auto_merge", 0.90))
    alias_min_th = float(cfg.get("alias_min", 0.78))

    # Stage 1: Exact canonical match (same type)
    exact = db.execute(
        select(KnowledgeEntity).where(
            KnowledgeEntity.entity_type == etype,
            KnowledgeEntity.canonical_name == canon,
        )
    ).scalars().first()
    if exact:
        if metadata:
            current_meta = json.loads(exact.metadata_json or "{}")
            merged_meta = {**current_meta, **{k: v for k, v in metadata.items() if v is not None}}
            if merged_meta != current_meta:
                exact.metadata_json = json.dumps(merged_meta)
                db.flush()
        return {
            "entity": exact,
            "created": False,
            "action": "exact_match",
            "matched_entity_id": exact.id,
            "score": 1.0,
            "blocked_reason": None,
        }

    # Stage 2: Semantic + lexical lookup against same-type entities
    best_candidate: Optional[KnowledgeEntity] = None
    best_score = 0.0
    best_lex = 0.0
    best_sem = 0.0

    if auto_merge_th <= 1.0 or alias_min_th <= 1.0:
        from app.services.graph_retriever import format_entity_text, search_seed_entities

        query_text = format_entity_text(etype, name, description)
        seeds = search_seed_entities(
            query=query_text,
            top_k=5,
            entity_types={etype},
            session_id=session_id,
            persist_dir=persist_dir,
            encoder=encoder,
        )
        for seed in seeds:
            cand_id = seed.get("entity_id")
            if cand_id is None:
                continue
            cand = db.get(KnowledgeEntity, int(cand_id))
            if not cand or cand.entity_type != etype:
                continue
            sem_score = float(seed.get("score", 0.0))
            ta, tb = _token_set(name), _token_set(cand.name)
            lex_score = (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
            if sem_score > best_score:
                best_score = sem_score
                best_lex = lex_score
                best_sem = sem_score
                best_candidate = cand

    # Stage 3: Auto-merge vs ALIAS_OF vs new entity
    if best_candidate is not None and best_score >= auto_merge_th:
        allowed, blocked_reason = _guardrails_allow_merge(name, best_candidate.name)
        if allowed:
            if metadata:
                try:
                    current_meta = json.loads(best_candidate.metadata_json or "{}")
                except (json.JSONDecodeError, TypeError):
                    current_meta = {}
                for k, v in metadata.items():
                    if v is not None and k not in current_meta:
                        current_meta[k] = v
                best_candidate.metadata_json = json.dumps(current_meta)
            _record_alias_provenance(
                best_candidate,
                mention=name,
                source_meeting_id=source_meeting_id,
                score=best_score,
                lexical_score=best_lex,
                semantic_score=best_sem,
                method="hybrid_auto_merge",
            )
            db.flush()
            return {
                "entity": best_candidate,
                "created": False,
                "action": "auto_merged",
                "matched_entity_id": best_candidate.id,
                "score": round(best_score, 4),
                "blocked_reason": None,
            }

        # Guardrail blocked unsafe auto-merge → keep separate + ALIAS_OF edge
        new_meta = dict(metadata or {})
        new_meta["merge_blocked_reason"] = blocked_reason
        new_entity = KnowledgeEntity(
            entity_type=etype,
            name=name.strip(),
            canonical_name=canon,
            description=description,
            source_meeting_id=source_meeting_id,
            metadata_json=json.dumps(new_meta),
        )
        db.add(new_entity)
        db.flush()
        create_relationship(
            db=db,
            source_id=new_entity.id,
            target_id=best_candidate.id,
            relation_type="ALIAS_OF",
            evidence=(
                f"Hybrid match confidence={best_score:.3f} "
                f"(semantic={best_sem:.3f}, lexical={best_lex:.3f}, "
                f"merge_blocked={blocked_reason})"
            ),
            source_meeting_id=source_meeting_id,
        )
        return {
            "entity": new_entity,
            "created": True,
            "action": "alias_linked_guardrail",
            "matched_entity_id": best_candidate.id,
            "score": round(best_score, 4),
            "blocked_reason": blocked_reason,
        }

    # Ambiguous band: keep separate and link with ALIAS_OF
    if best_candidate is not None and best_score >= alias_min_th:
        new_entity = KnowledgeEntity(
            entity_type=etype,
            name=name.strip(),
            canonical_name=canon,
            description=description,
            source_meeting_id=source_meeting_id,
            metadata_json=json.dumps(metadata or {}),
        )
        db.add(new_entity)
        db.flush()
        create_relationship(
            db=db,
            source_id=new_entity.id,
            target_id=best_candidate.id,
            relation_type="ALIAS_OF",
            evidence=(
                f"Hybrid match confidence={best_score:.3f} "
                f"(semantic={best_sem:.3f}, lexical={best_lex:.3f})"
            ),
            source_meeting_id=source_meeting_id,
        )
        return {
            "entity": new_entity,
            "created": True,
            "action": "alias_linked",
            "matched_entity_id": best_candidate.id,
            "score": round(best_score, 4),
            "blocked_reason": None,
        }

    # No sufficiently close match → create standalone entity
    new_entity = KnowledgeEntity(
        entity_type=etype,
        name=name.strip(),
        canonical_name=canon,
        description=description,
        source_meeting_id=source_meeting_id,
        metadata_json=json.dumps(metadata or {}),
    )
    db.add(new_entity)
    db.flush()
    return {
        "entity": new_entity,
        "created": True,
        "action": "created",
        "matched_entity_id": None,
        "score": round(best_score, 4) if best_candidate is not None else None,
        "blocked_reason": None,
    }


def normalize_name(name: str) -> str:
    """Canonicalize entity name for resolution (lowercase, stripped)."""
    return " ".join((name or "").strip().lower().split())


def _token_set(text: str) -> set[str]:
    """Extract significant lowercase tokens for fuzzy task matching."""
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "will", "shall",
        "must", "should", "can", "our", "your", "their", "are", "was", "were",
        "been", "have", "has", "had", "item", "task", "action", "meeting",
    }
    return {t for t in re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower()) if t not in stop_words}


def _task_similarity(a: str, b: str) -> float:
    """Compute similarity between two task titles using Jaccard + SequenceMatcher."""
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = _token_set(na), _token_set(nb)
    jaccard = len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    return max(jaccard, seq)


def _match_calendar_event_id(
    task_title: str,
    calendar_events: Optional[list[dict]],
    threshold: float = 0.55,
) -> Optional[int]:
    """Find the best matching CalendarEvent ID for a structured TASK title."""
    if not calendar_events or not task_title:
        return None

    best_id: Optional[int] = None
    best_score = 0.0
    for ev in calendar_events:
        ev_id = ev.get("id")
        ev_title = ev.get("title", "")
        if ev_id is None or not ev_title:
            continue
        score = _task_similarity(task_title, ev_title)
        if score > best_score:
            best_score = score
            best_id = ev_id

    return best_id if best_score >= threshold else None


def _get_or_create_entity_with_status(
    db: Session,
    entity_type: str,
    name: str,
    source_meeting_id: Optional[int] = None,
    description: Optional[str] = None,
    metadata: Optional[dict] = None
) -> tuple[KnowledgeEntity, bool]:
    """Find existing entity by canonical name and type, or create a new one.

    Returns (entity, created).
    """
    canon = normalize_name(name)
    stmt = select(KnowledgeEntity).where(
        KnowledgeEntity.entity_type == entity_type,
        KnowledgeEntity.canonical_name == canon
    )
    existing = db.execute(stmt).scalars().first()
    if existing:
        if metadata:
            current_meta = json.loads(existing.metadata_json or "{}")
            merged_meta = {**current_meta, **{k: v for k, v in metadata.items() if v is not None}}
            if merged_meta != current_meta:
                existing.metadata_json = json.dumps(merged_meta)
                db.flush()
        return existing, False

    new_entity = KnowledgeEntity(
        entity_type=entity_type,
        name=name.strip(),
        canonical_name=canon,
        description=description,
        source_meeting_id=source_meeting_id,
        metadata_json=json.dumps(metadata or {})
    )
    db.add(new_entity)
    db.flush()
    return new_entity, True


def get_or_create_entity(
    db: Session,
    entity_type: str,
    name: str,
    source_meeting_id: Optional[int] = None,
    description: Optional[str] = None,
    metadata: Optional[dict] = None
) -> KnowledgeEntity:
    """Find existing entity by canonical name and type, or create a new one."""
    entity, _ = _get_or_create_entity_with_status(
        db=db,
        entity_type=entity_type,
        name=name,
        source_meeting_id=source_meeting_id,
        description=description,
        metadata=metadata,
    )
    return entity


def create_relationship(
    db: Session,
    source_id: int,
    target_id: int,
    relation_type: str,
    evidence: Optional[str] = None,
    source_meeting_id: Optional[int] = None
) -> KnowledgeRelationship:
    """Create a directed relationship edge with supporting evidence."""
    stmt = select(KnowledgeRelationship).where(
        KnowledgeRelationship.source_id == source_id,
        KnowledgeRelationship.target_id == target_id,
        KnowledgeRelationship.relation_type == relation_type
    )
    existing = db.execute(stmt).scalars().first()
    if existing:
        return existing

    rel = KnowledgeRelationship(
        source_id=source_id,
        target_id=target_id,
        relation_type=relation_type,
        evidence=evidence,
        source_meeting_id=source_meeting_id
    )
    db.add(rel)
    db.flush()
    return rel


def _find_task_entity_for_resolution(
    db: Session,
    res: dict,
    threshold: float = 0.55,
) -> Optional[KnowledgeEntity]:
    """Locate the TASK entity matching a work_resolver output.

    Priority:
    1. Exact match on metadata_json['calendar_event_id'].
    2. Exact match on canonical_name.
    3. Fuzzy similarity fallback across TASK entities.
    """
    all_tasks = list(
        db.execute(
            select(KnowledgeEntity).where(KnowledgeEntity.entity_type == "TASK")
        ).scalars().all()
    )
    if not all_tasks:
        return None

    event_id = res.get("event_id")
    if event_id is not None:
        for task in all_tasks:
            try:
                meta = json.loads(task.metadata_json or "{}")
            except (json.JSONDecodeError, TypeError):
                meta = {}
            if meta.get("calendar_event_id") == event_id:
                return task

    res_title = res.get("title", "")
    task_canon = normalize_name(res_title)
    if task_canon:
        for task in all_tasks:
            if task.canonical_name == task_canon:
                return task

    best_task: Optional[KnowledgeEntity] = None
    best_score = 0.0
    for task in all_tasks:
        score = _task_similarity(res_title, task.name)
        if score > best_score:
            best_score = score
            best_task = task

    return best_task if best_score >= threshold else None


def sync_meeting_to_knowledge_graph(
    db: Session,
    meeting_id: int,
    meeting_title: str,
    speakers: list[str],
    structured_report: dict,
    resolutions: Optional[list[dict]] = None,
    calendar_events: Optional[list[dict]] = None,
    topics: Optional[list[str]] = None,
) -> dict:
    """Ingest a meeting and its structured report into the relational knowledge layer.

    Populates:
    - MEETING entity
    - PERSON entities + PARTICIPATED_IN relations
    - DECISION entities + DECIDED_IN relations
    - TASK entities + CREATED_IN relations + OWNS relations
    - BLOCKER entities + RAISED_IN relations + BLOCKS relations (to matching tasks/decisions)
    - TOPIC entities + TOPIC relations (when ``topics`` are supplied)
    - RESOLVES / CANCELS relations from work_resolver outputs
    """
    created_counts = {"entities": 0, "relationships": 0}

    # 1. Meeting Node
    meeting_entity, created = _get_or_create_entity_with_status(
        db=db,
        entity_type="MEETING",
        name=meeting_title,
        source_meeting_id=meeting_id,
        description=structured_report.get("summary")
    )
    if created:
        created_counts["entities"] += 1

    # 2. People & Attendance
    person_entities = {}
    for speaker in speakers:
        if not speaker or speaker.lower() in {"unknown", "unassigned"}:
            continue
        person, created = _get_or_create_entity_with_status(
            db=db,
            entity_type="PERSON",
            name=speaker,
            source_meeting_id=meeting_id
        )
        if created:
            created_counts["entities"] += 1
        person_entities[normalize_name(speaker)] = person
        create_relationship(
            db=db,
            source_id=person.id,
            target_id=meeting_entity.id,
            relation_type="PARTICIPATED_IN",
            evidence=f"{speaker} attended {meeting_title}",
            source_meeting_id=meeting_id
        )
        created_counts["relationships"] += 1

    # 3. Decisions
    meeting_decisions: list[KnowledgeEntity] = []
    for dec in structured_report.get("decisions", []):
        dec_text = dec.get("decision", "")
        if not dec_text:
            continue
        evidence = dec.get("evidence", "")
        dec_entity, created = _get_or_create_entity_with_status(
            db=db,
            entity_type="DECISION",
            name=dec_text,
            source_meeting_id=meeting_id,
            description=evidence
        )
        if created:
            created_counts["entities"] += 1
        meeting_decisions.append(dec_entity)
        create_relationship(
            db=db,
            source_id=dec_entity.id,
            target_id=meeting_entity.id,
            relation_type="DECIDED_IN",
            evidence=evidence,
            source_meeting_id=meeting_id
        )
        created_counts["relationships"] += 1

    # 4. Tasks & Ownership
    meeting_tasks: list[KnowledgeEntity] = []
    for task in structured_report.get("tasks", []):
        task_title = task.get("title") or task.get("task", "")
        if not task_title:
            continue
        evidence = task.get("evidence", "")
        assignee = task.get("assignee") or task.get("owner")
        due_date = task.get("due_date") or task.get("deadline")
        task_meta = {"due_date": due_date, "assignee": assignee}
        matched_event_id = _match_calendar_event_id(task_title, calendar_events)
        if matched_event_id is not None:
            task_meta["calendar_event_id"] = matched_event_id

        task_entity, created = _get_or_create_entity_with_status(
            db=db,
            entity_type="TASK",
            name=task_title,
            source_meeting_id=meeting_id,
            description=task.get("description"),
            metadata=task_meta
        )
        if created:
            created_counts["entities"] += 1
        meeting_tasks.append(task_entity)

        create_relationship(
            db=db,
            source_id=task_entity.id,
            target_id=meeting_entity.id,
            relation_type="CREATED_IN",
            evidence=evidence,
            source_meeting_id=meeting_id
        )
        created_counts["relationships"] += 1

        if assignee and normalize_name(assignee) in person_entities:
            owner_person = person_entities[normalize_name(assignee)]
            create_relationship(
                db=db,
                source_id=owner_person.id,
                target_id=task_entity.id,
                relation_type="OWNS",
                evidence=evidence,
                source_meeting_id=meeting_id
            )
            created_counts["relationships"] += 1

    # 5. Blockers & Risks (+ BLOCKS edges to overlapping tasks/decisions)
    blockable_targets = meeting_tasks + meeting_decisions
    for blocker in structured_report.get("blockers", []):
        issue = blocker.get("issue", "")
        if not issue:
            continue
        evidence = blocker.get("evidence", "")
        blocker_entity, created = _get_or_create_entity_with_status(
            db=db,
            entity_type="BLOCKER",
            name=issue,
            source_meeting_id=meeting_id,
            description=evidence
        )
        if created:
            created_counts["entities"] += 1
        create_relationship(
            db=db,
            source_id=blocker_entity.id,
            target_id=meeting_entity.id,
            relation_type="RAISED_IN",
            evidence=evidence,
            source_meeting_id=meeting_id
        )
        created_counts["relationships"] += 1

        blocker_tokens = _token_set(f"{issue} {evidence}")
        for target_entity in blockable_targets:
            target_tokens = _token_set(target_entity.name)
            if blocker_tokens and target_tokens and (blocker_tokens & target_tokens):
                create_relationship(
                    db=db,
                    source_id=blocker_entity.id,
                    target_id=target_entity.id,
                    relation_type="BLOCKS",
                    evidence=evidence,
                    source_meeting_id=meeting_id,
                )
                created_counts["relationships"] += 1

    # 5b. Topics (+ TOPIC edges from meeting)
    if topics:
        for topic_name in topics:
            clean_topic = (topic_name or "").strip()
            if not clean_topic:
                continue
            topic_entity, created = _get_or_create_entity_with_status(
                db=db,
                entity_type="TOPIC",
                name=clean_topic,
                source_meeting_id=meeting_id,
            )
            if created:
                created_counts["entities"] += 1
            create_relationship(
                db=db,
                source_id=meeting_entity.id,
                target_id=topic_entity.id,
                relation_type="TOPIC",
                evidence=f"{meeting_title} covered {clean_topic}",
                source_meeting_id=meeting_id,
            )
            created_counts["relationships"] += 1

    # 6. Work Resolutions
    if resolutions:
        for res in resolutions:
            matched_task = _find_task_entity_for_resolution(db, res)
            if matched_task:
                create_relationship(
                    db=db,
                    source_id=meeting_entity.id,
                    target_id=matched_task.id,
                    relation_type="RESOLVES" if res.get("status") == "RESOLVED" else "CANCELS",
                    evidence=res.get("reason"),
                    source_meeting_id=meeting_id
                )
                created_counts["relationships"] += 1

    db.commit()
    return created_counts


def delete_meeting_knowledge(db: Session, meeting_id: int) -> dict:
    """Remove knowledge graph edges and orphaned entities created for a meeting.

    Shared entities (e.g. a PERSON who also participated in other meetings, or a
    TASK referenced by a RESOLVES edge from a later meeting) are preserved.
    """
    rel_result = db.execute(
        delete(KnowledgeRelationship).where(
            KnowledgeRelationship.source_meeting_id == meeting_id
        )
    )
    deleted_relationships = rel_result.rowcount or 0
    db.flush()

    candidate_entities = list(
        db.execute(
            select(KnowledgeEntity).where(
                KnowledgeEntity.source_meeting_id == meeting_id
            )
        ).scalars().all()
    )

    deleted_entities = 0
    deleted_entity_ids: list[int] = []
    for entity in candidate_entities:
        has_edge = db.execute(
            select(KnowledgeRelationship.id).where(
                or_(
                    KnowledgeRelationship.source_id == entity.id,
                    KnowledgeRelationship.target_id == entity.id,
                )
            ).limit(1)
        ).first()
        if not has_edge:
            deleted_entity_ids.append(entity.id)
            db.delete(entity)
            deleted_entities += 1

    db.flush()
    return {
        "deleted_relationships": deleted_relationships,
        "deleted_entities": deleted_entities,
        "deleted_entity_ids": deleted_entity_ids,
    }


def get_connected_knowledge(db: Session, entity_id: int) -> dict:
    """Retrieve an entity and all its directly connected neighbors and evidence."""
    entity = db.get(KnowledgeEntity, entity_id)
    if not entity:
        return {}

    # Outgoing relationships
    out_stmt = select(KnowledgeRelationship).where(KnowledgeRelationship.source_id == entity_id)
    outgoing = list(db.execute(out_stmt).scalars().all())

    # Incoming relationships
    in_stmt = select(KnowledgeRelationship).where(KnowledgeRelationship.target_id == entity_id)
    incoming = list(db.execute(in_stmt).scalars().all())

    neighbor_ids = {r.target_id for r in outgoing} | {r.source_id for r in incoming}
    neighbors = {}
    if neighbor_ids:
        n_stmt = select(KnowledgeEntity).where(KnowledgeEntity.id.in_(neighbor_ids))
        for n in db.execute(n_stmt).scalars().all():
            neighbors[n.id] = {
                "id": n.id,
                "type": n.entity_type,
                "name": n.name,
                "description": n.description,
            }

    connections = []
    for r in outgoing:
        connections.append({
            "relation_id": r.id,
            "direction": "OUTGOING",
            "relation_type": r.relation_type,
            "connected_entity": neighbors.get(r.target_id),
            "evidence": r.evidence,
            "source_meeting_id": r.source_meeting_id,
        })

    for r in incoming:
        connections.append({
            "relation_id": r.id,
            "direction": "INCOMING",
            "relation_type": r.relation_type,
            "connected_entity": neighbors.get(r.source_id),
            "evidence": r.evidence,
            "source_meeting_id": r.source_meeting_id,
        })

    return {
        "entity": {
            "id": entity.id,
            "type": entity.entity_type,
            "name": entity.name,
            "description": entity.description,
            "source_meeting_id": entity.source_meeting_id,
            "metadata": json.loads(entity.metadata_json or "{}"),
        },
        "connections_count": len(connections),
        "connections": connections,
    }


def list_knowledge_entities(
    db: Session,
    entity_type: Optional[str] = None,
    limit: int = 100
) -> list[dict]:
    """List entities with their connection count."""
    stmt = select(KnowledgeEntity)
    if entity_type:
        stmt = stmt.where(KnowledgeEntity.entity_type == entity_type.upper())
    stmt = stmt.order_by(KnowledgeEntity.id.desc()).limit(limit)
    entities = list(db.execute(stmt).scalars().all())

    results = []
    for e in entities:
        out_stmt = select(func.count()).select_from(KnowledgeRelationship).where(KnowledgeRelationship.source_id == e.id)
        in_stmt = select(func.count()).select_from(KnowledgeRelationship).where(KnowledgeRelationship.target_id == e.id)
        out_count = db.scalar(out_stmt) or 0
        in_count = db.scalar(in_stmt) or 0
        results.append({
            "id": e.id,
            "type": e.entity_type,
            "name": e.name,
            "description": e.description,
            "source_meeting_id": e.source_meeting_id,
            "connection_count": out_count + in_count,
        })
    return results


def get_knowledge_facts_for_query(
    db: Session,
    query: str,
    max_entities: int = 5
) -> list[dict]:
    """Retrieve verified relational facts and evidence quotes for entities matching query terms."""
    if not query or not query.strip():
        return []

    import re
    stop_words = {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "the", "and", "for", "with", "that", "this", "from", "will", "shall",
        "must", "should", "can", "our", "your", "their", "are", "was", "were",
        "been", "have", "has", "had", "did", "does", "about", "any", "all"
    }
    raw_tokens = [w.lower() for w in re.findall(r"\b[a-zA-Z0-9\.\-']{3,}\b", query)]
    tokens = [t for t in raw_tokens if t not in stop_words]
    if not tokens:
        tokens = raw_tokens

    if not tokens:
        return []

    conditions = [KnowledgeEntity.canonical_name.like(f"%{tok}%") for tok in tokens[:8]]
    stmt = select(KnowledgeEntity).where(or_(*conditions)).limit(max_entities)
    matched_entities = list(db.execute(stmt).scalars().all())

    if not matched_entities:
        return []

    entity_ids = {e.id for e in matched_entities}
    rel_stmt = select(KnowledgeRelationship).where(
        or_(
            KnowledgeRelationship.source_id.in_(entity_ids),
            KnowledgeRelationship.target_id.in_(entity_ids)
        )
    ).limit(20)
    relationships = list(db.execute(rel_stmt).scalars().all())

    if not relationships:
        return []

    all_entity_ids = entity_ids.union({r.source_id for r in relationships}, {r.target_id for r in relationships})
    e_stmt = select(KnowledgeEntity).where(KnowledgeEntity.id.in_(all_entity_ids))
    entity_map = {e.id: e for e in db.execute(e_stmt).scalars().all()}

    facts = []
    seen = set()
    for r in relationships:
        if r.id in seen:
            continue
        seen.add(r.id)
        src = entity_map.get(r.source_id)
        tgt = entity_map.get(r.target_id)
        if not src or not tgt:
            continue
        facts.append({
            "relation_id": r.id,
            "source": {"id": src.id, "type": src.entity_type, "name": src.name},
            "relation_type": r.relation_type,
            "target": {"id": tgt.id, "type": tgt.entity_type, "name": tgt.name},
            "evidence": r.evidence,
            "source_meeting_id": r.source_meeting_id
        })

    return facts


def build_knowledge_evidence_context(facts: list[dict]) -> str:
    """Format verified knowledge facts into a grounded context block for Q&A."""
    if not facts:
        return ""

    lines = ["Verified Knowledge Graph Facts:"]
    for f in facts:
        src = f["source"]
        tgt = f["target"]
        rel = f["relation_type"]
        ev = f.get("evidence")
        line = f"- {src['name']} ({src['type']}) {rel} {tgt['name']} ({tgt['type']})"
        if ev:
            line += f' | Evidence: "{ev}"'
        lines.append(line)
    return "\n".join(lines)
