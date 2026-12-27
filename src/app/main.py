import logging
import os
import datetime
import json
from pathlib import Path

from dotenv import load_dotenv

from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, File, Request, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import APIError
from app.settings import PROJECT_ROOT, get_settings
from sqlalchemy import select
from sqlalchemy.orm import Session
from app import crud
from app.database import (
    INCOGNITO_HEADER,
    _is_valid_incognito_id,
    clear_incognito_session,
    get_db,
    init_db,
)
from app.schemas import (
    TranscriptProcessRequest, TranscriptProcessResponse,
    MeetingQueryRequest, MeetingQueryResponse,
    SentimentAnalysisRequest, SentimentAnalysisResponse,
    MeetingSummaryRequest, MeetingSummaryResponse,
    CrossMeetingAnalysisRequest, CrossMeetingAnalysisResponse,
    IntelligenceExtractionRequest, IntelligenceExtractionResponse,
    StructuredExtractionRequest, StructuredExtractionResponse,
    CalendarEventCreate, CalendarEventResponse,
    KnowledgeQueryRequest, KnowledgeQueryResponse, KnowledgeSource,
)

from app.services.groq_service import generate_answer
from app.services.context_retriever import retrieve_context
from app.services.chunker import chunk_meeting_transcript
from app.services.vector_store import (
    add_chunks,
    clear_incognito_vectors,
    delete_meeting_chunks,
)
from app.services.graph_retriever import delete_entity_vectors, index_entities
from app.services import (
    process_transcript, answer_query, analyze_transcript_sentiment,
    generate_summary, analyze_cross_meeting_query, extract_intelligence,
    extract_structured_report
)

logger = logging.getLogger(__name__)

load_dotenv(PROJECT_ROOT / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Initialize database tables on startup
    init_db()
    yield


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="Meeting intelligence platform — extract decisions, actions, and sentiment from transcripts",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


def _get_incognito_session_id(request: Request) -> str | None:
    """Return validated X-Incognito-Session ID or None for normal mode."""
    session_id = request.headers.get(INCOGNITO_HEADER)
    return session_id if _is_valid_incognito_id(session_id) else None


@app.delete("/session/incognito", status_code=200)
async def clear_incognito_endpoint(request: Request):
    """Dispose the ephemeral in-memory database and FAISS vectors for an incognito session."""
    session_id = request.headers.get(INCOGNITO_HEADER)
    db_cleared = clear_incognito_session(session_id)
    vec_cleared = clear_incognito_vectors(session_id if _is_valid_incognito_id(session_id) else None)
    return {"cleared": db_cleared or vec_cleared, "db_cleared": db_cleared, "vectors_cleared": vec_cleared}


# Transcript processing endpoints
@app.post("/transcripts/process", response_model=TranscriptProcessResponse)
async def process_transcript_endpoint(request: TranscriptProcessRequest):
    """Process a meeting transcript and return structured metadata."""
    result = process_transcript(request.transcript)
    return result


# Intelligence Extraction endpoint
@app.post("/transcripts/extract", response_model=IntelligenceExtractionResponse)
async def extract_intelligence_endpoint(request: IntelligenceExtractionRequest):
    """Extract high-value, deduplicated, prioritized intelligence from a transcript."""
    processed = process_transcript(request.transcript)
    result = extract_intelligence(processed)
    return result


# Structured (evidence-anchored) extraction endpoints
@app.post("/transcripts/analyze", response_model=StructuredExtractionResponse)
async def analyze_transcript_endpoint(request: StructuredExtractionRequest):
    """Extract the structured report from a typed/pasted transcript.

    Returns only what the transcript explicitly supports; assignee and
    due_date are null unless the transcript states them.
    """
    return extract_structured_report(request.transcript)


# Transcript file extensions accepted by the upload endpoint
_TRANSCRIPT_SUFFIXES = (".txt", ".vtt", ".md")


@app.post("/transcripts/analyze/file", response_model=StructuredExtractionResponse)
async def analyze_transcript_file_endpoint(file: UploadFile = File(...)):
    """Extract the structured report from an uploaded transcript file."""
    filename = (file.filename or "").lower()
    if filename and not filename.endswith(_TRANSCRIPT_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{filename}'. Use .txt, .vtt or .md.",
        )

    raw_bytes = await file.read()
    transcript = raw_bytes.decode("utf-8", errors="replace")
    return extract_structured_report(transcript)


# Meeting Q&A endpoints
@app.post("/meetings/query", response_model=MeetingQueryResponse)
def meeting_query_endpoint(
    request: MeetingQueryRequest,
    http_request: Request,
    db: Session = Depends(get_db)
):
    incog_id = _get_incognito_session_id(http_request)
    # Retrieve stored meeting information via Dual RAG (or requested ablation mode)
    context = retrieve_context(
        db,
        request.query,
        mode=request.mode,
        session_id=incog_id,
    )
    # Include selected meeting transcripts
    selected_context = [
        {
            "type": "selected_meeting",
            "source_tag": "selected_meeting",
            "transcript": transcript
        }
        for transcript in request.context
        if transcript.strip()
    ]
    # Combine and normalize context records
    context = selected_context + context
    context = [
        record if isinstance(record, dict)
        else {
            "type": "transcript",
            "transcript": str(record)
        }
        for record in context
        if record is not None
    ]
    if not context:
        return {
            "answer": "No meeting information available.",
            "sources": []
        }

    # Generate answer using Groq; fall back to rule-based Q&A if unavailable or empty
    try:
        answer = generate_answer(request.query, context)
    except APIError as exc:
        logger.warning("Groq API failed: %s", type(exc).__name__)
        answer = ""

    if not answer:
        fallback_context = [
            t for t in request.context if isinstance(t, str) and t.strip()
        ]
        for record in context:
            record_type = record.get("type")
            if record_type == "selected_meeting":
                continue  # already included from request.context
            if record_type == "knowledge_graph":
                src = record.get("source") or {}
                tgt = record.get("target") or {}
                rel = record.get("relation_type", "")
                line = (
                    f"{src.get('name', '')} ({src.get('type', '')}) {rel} "
                    f"{tgt.get('name', '')} ({tgt.get('type', '')})"
                )
                if record.get("evidence"):
                    line += f' | Evidence: "{record["evidence"]}"'
                fallback_context.append("Verified Knowledge Graph Facts:\n- " + line)
                continue
            snippet = (
                record.get("text")
                or record.get("evidence")
                or record.get("transcript")
                or record.get("description")
            )
            if snippet:
                fallback_context.append(str(snippet))
            else:
                fallback_context.append(json.dumps(record, default=str))
        result = answer_query(request.query, fallback_context)
        if not result.get("sources") and context:
            # Preserve semantically retrieved Dual RAG sources even when keyword fallback misses
            result["sources"] = [
                {
                    "meeting": (
                        f"Meeting #{r.get('meeting_id') or r.get('source_meeting_id')}"
                        if (r.get("meeting_id") or r.get("source_meeting_id"))
                        else r.get("title", "Retrieved context")
                    ),
                    "snippet": str(
                        r.get("evidence")
                        or r.get("text")
                        or r.get("transcript")
                        or r.get("description")
                        or ""
                    )[:300],
                }
                for r in context[:5]
                if (r.get("evidence") or r.get("text") or r.get("transcript") or r.get("description"))
            ]
        result["answer"] = "[Rule-based fallback]\n" + result["answer"]
        return result

    # Build source references
    sources = []
    for record in context:
        record_type = record.get("type")
        meeting_id = (
            record.get("meeting_id")
            or record.get("source_meeting_id")
        )
        if record_type == "knowledge_graph":
            rel_type = record.get("relation_type") or ""
            src = record.get("source") or {}
            tgt = record.get("target") or {}
            snippet = (
                record.get("evidence")
                or f"{src.get('name', '')} {rel_type} {tgt.get('name', '')}".strip()
            )
            label = (
                f"Decision (Meeting #{meeting_id})"
                if rel_type == "DECIDED_IN" and meeting_id
                else (
                    f"Knowledge Graph (Meeting #{meeting_id})"
                    if meeting_id
                    else "Knowledge Graph"
                )
            )
            if snippet:
                sources.append({"meeting": label, "snippet": str(snippet)[:300]})
            continue
        if record_type == "calendar_event":
            cal_title = record.get("title") or "Calendar task"
            cal_status = record.get("status") or "ACTIVE"
            cal_owner = record.get("owner") or "Unassigned"
            cal_due = record.get("deadline") or "unscheduled"
            sources.append({
                "meeting": f"Calendar (Meeting #{meeting_id})" if meeting_id else "Calendar",
                "snippet": f"{cal_title} — {cal_owner}, due {cal_due} [{cal_status}]"[:300],
            })
            continue
        snippet = (
            record.get("evidence")
            or record.get("text")
            or record.get("transcript")
            or record.get("description")
        )
        if snippet:
            sources.append({
                "meeting": (
                    f"Meeting #{meeting_id}"
                    if meeting_id
                    else record.get("title", "Selected meeting")
                ),
                "snippet": str(snippet)[:300]
            })

    return {
        "answer": answer,
        "sources": sources
    }


# Sentiment Analysis endpoints
@app.post("/meetings/sentiment", response_model=SentimentAnalysisResponse)
async def sentiment_analysis_endpoint(request: SentimentAnalysisRequest):
    """Analyze sentiment and tone in a meeting transcript."""
    result = analyze_transcript_sentiment(request.transcript)
    return result


# Meeting Summary endpoints
@app.post("/meetings/summary", response_model=MeetingSummaryResponse)
async def meeting_summary_endpoint(request: MeetingSummaryRequest):
    """Generate a high-level summary of a meeting."""
    result = generate_summary(
        decisions=request.decisions,
        action_items=request.action_items,
        sentiment_timeline=request.sentiment_timeline,
        speaker_summary=request.speaker_summary
    )
    return result


# Cross-Meeting Analysis endpoints
@app.post("/meetings/cross-analyze", response_model=CrossMeetingAnalysisResponse)
async def cross_meeting_analysis_endpoint(request: CrossMeetingAnalysisRequest):
    """Answer complex queries requiring information from multiple meetings."""
    result = analyze_cross_meeting_query(
        query=request.query,
        meetings=request.meetings
    )
    return result


# Meeting Management
@app.get("/meetings", status_code=200)
async def list_meetings(db: Session = Depends(get_db)):
    """List all processed meetings."""
    from app.models import Meeting
    stmt = select(Meeting).order_by(Meeting.date.desc())
    meetings = list(db.execute(stmt).scalars().all())
    return meetings


@app.get("/meetings/{meeting_id}", status_code=200)
async def get_meeting(meeting_id: int, db: Session = Depends(get_db)):
    """Get a single meeting by ID."""
    from app.models import Meeting
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return meeting


@app.delete("/meetings/{meeting_id}", status_code=200)
async def delete_meeting(
    meeting_id: int,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """Delete a meeting and clean up associated calendar events, KG records, and FAISS vectors."""
    from app.models import Meeting, CalendarEvent
    from app.services.knowledge_service import delete_meeting_knowledge
    from sqlalchemy import delete as sa_delete
    incog_id = _get_incognito_session_id(http_request)
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    db.execute(sa_delete(CalendarEvent).where(CalendarEvent.source_meeting_id == meeting_id))
    kg_deleted = delete_meeting_knowledge(db, meeting_id)
    db.delete(meeting)
    db.commit()

    # Remove meeting chunks and orphaned KG entity vectors from FAISS
    chunks_removed = delete_meeting_chunks(meeting_id, session_id=incog_id)
    entity_vecs_removed = delete_entity_vectors(
        kg_deleted.get("deleted_entity_ids", []),
        session_id=incog_id,
    )
    return {
        "message": "Meeting deleted successfully",
        "id": meeting_id,
        "knowledge_deleted": kg_deleted,
        "vectors_deleted": {
            "chunks": chunks_removed,
            "entities": entity_vecs_removed,
        },
    }


@app.post("/meetings", status_code=201)
async def save_meeting(
    data: dict,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """Save a processed meeting, resolve completed calendar tasks, sync KG, and index FAISS vectors."""
    from app.models import Meeting, CalendarEvent
    from app.services.work_resolver import detect_work_resolutions
    from sqlalchemy import select as sa_select
    incog_id = _get_incognito_session_id(http_request)
    
    # 1. Normalize and Save Meeting
    raw_processed = data.get("processed_data", {})
    if isinstance(raw_processed, str):
        try:
            processed_data_dict = json.loads(raw_processed)
        except Exception:
            processed_data_dict = {}
    elif isinstance(raw_processed, dict):
        processed_data_dict = raw_processed
    else:
        processed_data_dict = {}

    raw_speakers = data.get("speakers", [])
    if isinstance(raw_speakers, str):
        try:
            speakers_list = json.loads(raw_speakers)
        except Exception:
            speakers_list = [raw_speakers] if raw_speakers else []
    elif isinstance(raw_speakers, list):
        speakers_list = raw_speakers
    else:
        speakers_list = []

    transcript_text = data.get("transcript", "")
    meeting_title = data.get("title", "Untitled Meeting")

    db_meeting = Meeting(
        title=meeting_title,
        word_count=data.get("word_count", 0),
        speakers=json.dumps(speakers_list),
        transcript=transcript_text,
        processed_data=json.dumps(processed_data_dict)
    )
    db.add(db_meeting)
    db.commit()
    db.refresh(db_meeting)

    # 2. Check for Resolutions against Existing Active Calendar Events
    active_events_query = sa_select(CalendarEvent).where(CalendarEvent.status == "ACTIVE")
    active_events = list(db.execute(active_events_query).scalars().all())

    active_event_dicts = [
        {
            "id": e.id,
            "title": e.title,
            "description": e.description,
            "owner": e.owner,
            "date": e.date,
            "priority": e.priority
        }
        for e in active_events
    ]

    decisions = processed_data_dict.get("decisions", [])
    action_items = processed_data_dict.get("action_items", [])

    detected_resolutions = detect_work_resolutions(
        active_events=active_event_dicts,
        meeting_title=meeting_title,
        decisions=decisions,
        transcript=transcript_text,
        raw_action_items=action_items
    )

    resolved_event_ids = set()
    for res in detected_resolutions:
        event_id = res["event_id"]
        crud.resolve_calendar_event(
            db=db,
            event_id=event_id,
            reason=res["reason"],
            status=res["status"]
        )
        resolved_event_ids.add(event_id)

    # 3. Auto-assign Action Items to Calendar
    created_calendar_events = []
    for item in action_items:
        deadline = item.get("deadline") or item.get("when")
        if not deadline or str(deadline).lower() in ["tbd", "unknown", "none", "-"]:
            deadline = (datetime.datetime.now() + datetime.timedelta(days=3)).strftime("%Y-%m-%d")
        
        # Clean any [UNRESOLVED] prefix from calendar date
        clean_deadline = str(deadline).replace("[UNRESOLVED]", "").strip()
        if not clean_deadline:
            clean_deadline = (datetime.datetime.now() + datetime.timedelta(days=3)).strftime("%Y-%m-%d")

        prio = str(item.get("priority") or "MEDIUM").strip().upper()
        if prio not in ["HIGH", "MEDIUM", "LOW"]:
            prio = "MEDIUM"

        event_data = CalendarEventCreate(
            title=(item.get("task") or item.get("what") or "Unnamed Task").strip() or "Unnamed Task",
            description=f"Action item from meeting: {db_meeting.title}",
            date=clean_deadline,
            owner=(item.get("owner") or item.get("who") or "Unassigned").strip() or "Unassigned",
            priority=prio,
            source_meeting_id=db_meeting.id,
            status="ACTIVE"
        )
        created_event = crud.create_calendar_event(db, event_data)
        created_calendar_events.append({
            "id": created_event.id,
            "title": created_event.title,
            "owner": created_event.owner,
            "date": created_event.date,
        })

    # 4. Ingest into Relational Knowledge Layer
    from app.services.knowledge_service import sync_meeting_to_knowledge_graph
    from app.services.structured_extractor import extract_structured_report
    structured_report = extract_structured_report(transcript_text)

    sync_meeting_to_knowledge_graph(
        db=db,
        meeting_id=db_meeting.id,
        meeting_title=meeting_title,
        speakers=speakers_list,
        structured_report=structured_report,
        resolutions=detected_resolutions,
        calendar_events=created_calendar_events,
    )

    # 5. Index speaker-turn chunks and KG entities into FAISS (disk or RAM-only Incognito)
    from app.models import KnowledgeEntity
    indexed_chunks = 0
    indexed_entities = 0
    try:
        chunks = chunk_meeting_transcript(db_meeting.id, transcript_text)
        if chunks:
            indexed_chunks = add_chunks(chunks, session_id=incog_id)

        meeting_entities = list(
            db.execute(
                select(KnowledgeEntity).where(
                    KnowledgeEntity.source_meeting_id == db_meeting.id
                )
            ).scalars().all()
        )
        if meeting_entities:
            indexed_entities = index_entities(
                [
                    {
                        "id": e.id,
                        "entity_type": e.entity_type,
                        "name": e.name,
                        "description": e.description,
                        "source_meeting_id": e.source_meeting_id,
                    }
                    for e in meeting_entities
                ],
                session_id=incog_id,
            )
    except Exception as exc:
        logger.warning("FAISS indexing skipped for meeting %s: %s", db_meeting.id, type(exc).__name__)

    return {
        "meeting": {
            "id": db_meeting.id,
            "title": db_meeting.title,
            "date": db_meeting.date.isoformat() if hasattr(db_meeting.date, "isoformat") else str(db_meeting.date or ""),
            "word_count": db_meeting.word_count,
            "speakers": db_meeting.speakers,
            "transcript": db_meeting.transcript,
            "processed_data": db_meeting.processed_data,
        },
        "resolutions": detected_resolutions,
        "indexed": {"chunks": indexed_chunks, "entities": indexed_entities},
    }


# Knowledge Graph Endpoints
@app.get("/knowledge/entities")
async def list_entities(type: str | None = None, limit: int = 100, db: Session = Depends(get_db)):
    """List knowledge entities with their connection counts."""
    from app.services.knowledge_service import list_knowledge_entities
    return list_knowledge_entities(db=db, entity_type=type, limit=limit)


@app.get("/knowledge/entity/{entity_id}")
async def get_entity_connections(entity_id: int, db: Session = Depends(get_db)):
    """Get an entity with all its connected neighbors and verbatim evidence."""
    from app.services.knowledge_service import get_connected_knowledge
    result = get_connected_knowledge(db=db, entity_id=entity_id)
    if not result:
        raise HTTPException(status_code=404, detail="Entity not found")
    return result


@app.post("/knowledge/query", response_model=KnowledgeQueryResponse)
async def knowledge_query_endpoint(
    request: KnowledgeQueryRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """Answer questions using fused Dual RAG (Vector RAG + GraphRAG) and meeting transcripts.

    Supports ``mode`` ∈ {keyword, vector, graph, dual} (default ``dual``).
    Optionally scope to a specific meeting via ``meeting_id``.
    """
    from app.models import Meeting
    from app.services.knowledge_service import build_knowledge_evidence_context

    incog_id = _get_incognito_session_id(http_request)
    context: list[str] = []
    sources: list[KnowledgeSource] = []

    # 1. Pull fused Dual RAG records (Vector chunks + KG triples + Calendar state)
    retrieved = retrieve_context(
        db,
        request.question,
        limit=request.limit,
        mode=request.mode,
        meeting_id=request.meeting_id,
        session_id=incog_id,
    )
    kg_facts = [r for r in retrieved if r.get("source_tag") == "kg_triple"]
    if kg_facts:
        kg_context = build_knowledge_evidence_context(kg_facts)
        if kg_context:
            context.append(kg_context)
        for f in kg_facts:
            sources.append(
                KnowledgeSource(
                    meeting=(
                        f"Meeting #{f['source_meeting_id']}"
                        if f.get("source_meeting_id")
                        else None
                    ),
                    entity_type=f["source"]["type"],
                    entity_name=f["source"]["name"],
                    relation_type=f["relation_type"],
                    evidence=f.get("evidence"),
                )
            )

    for rec in retrieved:
        if rec.get("source_tag") == "vector_chunk" and rec.get("text"):
            context.append(rec["text"])
            mid = rec.get("meeting_id")
            sources.append(
                KnowledgeSource(
                    meeting=f"Meeting #{mid}" if mid else None,
                    entity_type="CHUNK",
                    entity_name=rec.get("speaker") or "Speaker",
                    evidence=str(rec["text"])[:300],
                )
            )

    # 2. If a meeting_id is given, ensure it exists and include its transcript as context
    if request.meeting_id is not None:
        meeting = db.get(Meeting, request.meeting_id)
        if meeting:
            if meeting.transcript and meeting.transcript not in context:
                context.append(meeting.transcript)
            preview = (
                meeting.transcript[:200] + "..."
                if len(meeting.transcript) > 200
                else meeting.transcript
            )
            sources.append(
                KnowledgeSource(
                    meeting=meeting.title,
                    entity_type="MEETING",
                    entity_name=meeting.title,
                    evidence=preview,
                )
            )
        else:
            raise HTTPException(
                status_code=404, detail=f"Meeting {request.meeting_id} not found"
            )

    if not context:
        return KnowledgeQueryResponse(
            answer="No relevant information found in the knowledge base.",
            sources=[],
        )

    # 3. Answer the question — try Groq first, fall back to rule-based
    answer_text = None
    try:
        answer_text = generate_answer(request.question, context)
    except APIError as exc:
        logger.warning("Groq API failed: %s", type(exc).__name__)
        # Fall through to rule-based Q&A
        answer_text = None

    if not answer_text:
        # Rule-based fallback using existing Q&A engine
        fallback_context = [c for c in context if isinstance(c, str) and c.strip()]
        result = answer_query(request.question, fallback_context)
        answer_text = result.get(
            "answer",
            "The information is not available in the provided transcripts.",
        )

        # Merge rule-based sources without duplicating existing evidence
        seen_evidence = {s.evidence for s in sources if s.evidence}
        for s in result.get("sources", []):
            snippet = s.get("snippet")
            if snippet and snippet not in seen_evidence:
                sources.append(
                    KnowledgeSource(
                        meeting=s.get("meeting", "Knowledge Graph"),
                        evidence=snippet[:300],
                    )
                )
                seen_evidence.add(snippet)

    return KnowledgeQueryResponse(answer=answer_text, sources=sources)


# Calendar Endpoints
@app.get("/calendar", response_model=list[CalendarEventResponse])
async def list_calendar_events(
    skip: int = 0, 
    limit: int = 100, 
    include_resolved: bool = True,
    db: Session = Depends(get_db)
):
    """List all upcoming work/calendar events."""
    return crud.get_calendar_events(db, skip=skip, limit=limit, include_resolved=include_resolved)


@app.post("/calendar", response_model=CalendarEventResponse, status_code=201)
async def create_calendar_event(event: CalendarEventCreate, db: Session = Depends(get_db)):
    """Manually add an event to the calendar."""
    return crud.create_calendar_event(db, event)


@app.patch("/calendar/{event_id}/resolve", response_model=CalendarEventResponse)
async def resolve_calendar_event(
    event_id: int, 
    body: dict | None = None, 
    db: Session = Depends(get_db)
):
    """Resolve an event with explicit reasoning."""
    body = body or {}
    reason = body.get("reason", "Resolved based on meeting update.")
    status = body.get("status", "RESOLVED")
    updated = crud.resolve_calendar_event(db, event_id, reason=reason, status=status)
    if not updated:
        raise HTTPException(status_code=404, detail="Event not found")
    return updated


@app.delete("/calendar/{event_id}", status_code=200)
async def remove_calendar_event(event_id: int, db: Session = Depends(get_db)):
    """Delete a calendar event."""
    deleted = crud.delete_calendar_event(db, event_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"message": "Event deleted successfully", "id": event_id}


@app.post("/calendar/sync", status_code=200)
async def sync_calendar_from_meetings(db: Session = Depends(get_db)):
    """Rebuild calendar events from all saved meetings."""
    from app.models import Meeting, CalendarEvent
    from sqlalchemy import select as sa_select

    meetings = list(db.execute(sa_select(Meeting)).scalars().all())
    created = 0

    for meeting in meetings:
        # Check if this meeting already has calendar events
        existing = db.execute(
            sa_select(CalendarEvent).where(CalendarEvent.source_meeting_id == meeting.id)
        ).scalars().first()
        if existing:
            continue  # already synced

        try:
            processed_data_dict = json.loads(meeting.processed_data or "{}")
        except (json.JSONDecodeError, TypeError):
            continue

        action_items = processed_data_dict.get("action_items", [])
        for item in action_items:
            deadline = item.get("deadline") or item.get("when")
            if not deadline or str(deadline).lower() in ["tbd", "unknown", "none", "-"]:
                deadline = (datetime.datetime.now() + datetime.timedelta(days=3)).strftime("%Y-%m-%d")

            clean_deadline = str(deadline).replace("[UNRESOLVED]", "").strip()
            if not clean_deadline:
                clean_deadline = (datetime.datetime.now() + datetime.timedelta(days=3)).strftime("%Y-%m-%d")

            prio = str(item.get("priority") or "MEDIUM").strip().upper()
            if prio not in ["HIGH", "MEDIUM", "LOW"]:
                prio = "MEDIUM"

            event_data = CalendarEventCreate(
                title=(item.get("task") or item.get("what") or "Unnamed Task").strip() or "Unnamed Task",
                description=f"Action item from meeting: {meeting.title}",
                date=clean_deadline,
                owner=(item.get("owner") or item.get("who") or "Unassigned").strip() or "Unassigned",
                priority=prio,
                source_meeting_id=meeting.id
            )
            crud.create_calendar_event(db, event_data)
            created += 1

    return {"synced_meetings": len(meetings), "events_created": created}

# Mount the static frontend. Resolved from the package location so the app
# boots regardless of the working directory (e.g. `cd src && uvicorn ...`).
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/")
    async def root():
        return {"name": settings.app_name, "status": "healthy", "docs": "/docs"}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
