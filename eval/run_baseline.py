"""Run the Phase 1B retrieval baseline across all 4 modes on the frozen benchmark.

Runs strictly in **in-memory SQLite + RAM-only Incognito FAISS** — never reads
or writes ``app.db`` or ``data/faiss/``.

Usage:
    uv run python eval/run_baseline.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.models import Base, CalendarEvent, KnowledgeEntity, Meeting
from app.services.chunker import chunk_meeting_transcript
from app.services.context_retriever import retrieve_context
from app.services.graph_retriever import index_entities
from app.services.intelligence_extractor import extract_intelligence
from app.services.knowledge_service import sync_meeting_to_knowledge_graph
from app.services.structured_extractor import extract_structured_report
from app.services.transcript_processor import process_transcript
from app.services.vector_store import add_chunks, clear_incognito_vectors
from app.services.work_resolver import detect_work_resolutions

DATASET_DIR = ROOT / "eval" / "dataset"
RESULTS_PATH = ROOT / "eval" / "results" / "phase1b_baseline.json"
MODES = ("keyword", "vector", "graph", "dual")
SESSION_ID = "eval-benchmark-v1-ram"


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _extract_record_meeting_id(rec: dict) -> int | None:
    mid = rec.get("meeting_id")
    if mid is None:
        mid = rec.get("source_meeting_id")
    return int(mid) if mid is not None else None


def _extract_record_text(rec: dict) -> str:
    parts = [
        str(rec.get("text") or ""),
        str(rec.get("evidence") or ""),
        str(rec.get("transcript") or ""),
        str(rec.get("description") or ""),
        str(rec.get("title") or ""),
    ]
    return " ".join(p for p in parts if p).lower()


def _ingest_benchmark_corpus(db, meetings: list[dict], session_id: str) -> None:
    """Ingest M1-M8 in chronological order into in-memory DB + RAM-only FAISS."""
    for m in sorted(meetings, key=lambda x: x["date"]):
        transcript = m["transcript"]
        processed = process_transcript(transcript)
        intel = extract_intelligence(processed)
        structured = extract_structured_report(transcript)

        db_meeting = Meeting(
            id=m["meeting_id"],
            title=m["title"],
            word_count=processed["metadata"]["word_count"],
            speakers=json.dumps(m["speakers"]),
            transcript=transcript,
            processed_data=json.dumps(intel),
        )
        db.add(db_meeting)
        db.commit()
        db.refresh(db_meeting)

        active_events = [
            {
                "id": e.id,
                "title": e.title,
                "description": e.description,
                "owner": e.owner,
                "date": e.date,
                "priority": e.priority,
            }
            for e in db.query(CalendarEvent).filter_by(status="ACTIVE").all()
        ]
        resolutions = detect_work_resolutions(
            active_events=active_events,
            meeting_title=m["title"],
            decisions=intel.get("decisions", []),
            transcript=transcript,
            raw_action_items=intel.get("action_items", []),
        )
        for res in resolutions:
            ev = db.get(CalendarEvent, res["event_id"])
            if ev:
                ev.status = res["status"]
                ev.resolution_reason = res["reason"]
        db.commit()

        created_events = []
        for item in intel.get("action_items", []):
            ev = CalendarEvent(
                title=item.get("task") or "Unnamed Task",
                description=f"Action item from meeting: {m['title']}",
                date=str(item.get("deadline") or m["date"]).replace("[UNRESOLVED]", "").strip(),
                owner=item.get("owner") or "Unassigned",
                priority=item.get("priority") or "MEDIUM",
                source_meeting_id=db_meeting.id,
                status="ACTIVE",
            )
            db.add(ev)
            db.flush()
            created_events.append({
                "id": ev.id,
                "title": ev.title,
                "owner": ev.owner,
                "date": ev.date,
            })
        db.commit()

        sync_meeting_to_knowledge_graph(
            db=db,
            meeting_id=db_meeting.id,
            meeting_title=m["title"],
            speakers=m["speakers"],
            structured_report=structured,
            resolutions=resolutions,
            calendar_events=created_events,
            topics=m.get("topics"),
        )

        chunks = chunk_meeting_transcript(db_meeting.id, transcript)
        if chunks:
            add_chunks(chunks, session_id=session_id)

        meeting_entities = (
            db.query(KnowledgeEntity)
            .filter(KnowledgeEntity.source_meeting_id == db_meeting.id)
            .all()
        )
        if meeting_entities:
            index_entities(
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
                session_id=session_id,
            )


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def evaluate_mode(db, queries: list[dict], mode: str, session_id: str) -> dict:
    recall5_scores: list[float] = []
    recall10_scores: list[float] = []
    mrr_scores: list[float] = []
    evidence_hits: list[float] = []
    stale_leaks: list[float] = []
    lineage_hits: list[float] = []
    latencies_ms: list[float] = []
    per_query: list[dict] = []

    for q in queries:
        t0 = time.perf_counter()
        results = retrieve_context(
            db=db,
            query=q["query"],
            limit=10,
            mode=mode,
            session_id=session_id,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        gold_mids = set(q.get("gold_meeting_ids") or [])
        stale_mids = set(q.get("stale_meeting_ids") or [])
        gold_snippets = [s.lower() for s in (q.get("gold_evidence_snippets") or [])]

        top5_mids = {m for m in (_extract_record_meeting_id(r) for r in results[:5]) if m is not None}
        top10_mids = {m for m in (_extract_record_meeting_id(r) for r in results[:10]) if m is not None}
        combined_text = "\n".join(_extract_record_text(r) for r in results[:10])

        r5 = r10 = mrr = ev_hit = None
        if gold_mids:
            r5 = len(gold_mids & top5_mids) / len(gold_mids)
            r10 = len(gold_mids & top10_mids) / len(gold_mids)
            recall5_scores.append(r5)
            recall10_scores.append(r10)

            rr = 0.0
            for rank, rec in enumerate(results[:10], start=1):
                if _extract_record_meeting_id(rec) in gold_mids:
                    rr = 1.0 / rank
                    break
            mrr = rr
            mrr_scores.append(rr)

        if gold_snippets:
            hit = 1.0 if any(sn in combined_text for sn in gold_snippets) else 0.0
            ev_hit = hit
            evidence_hits.append(hit)

        stale_leak = None
        if q.get("temporal_intent") == "current" and stale_mids:
            stale_leak = 1.0 if (stale_mids & top10_mids) else 0.0
            stale_leaks.append(stale_leak)

        lineage = None
        if q.get("temporal_intent") == "historical" and len(gold_mids) >= 2:
            lineage = 1.0 if gold_mids.issubset(top10_mids) else 0.0
            lineage_hits.append(lineage)

        per_query.append({
            "query_id": q["query_id"],
            "category": q["category"],
            "latency_ms": round(elapsed_ms, 2),
            "recall_at_5": round(r5, 3) if r5 is not None else None,
            "recall_at_10": round(r10, 3) if r10 is not None else None,
            "mrr": round(mrr, 3) if mrr is not None else None,
            "evidence_hit": ev_hit,
            "stale_leak": stale_leak,
            "lineage_full": lineage,
        })

    return {
        "mode": mode,
        "recall_at_5": round(statistics.mean(recall5_scores), 4) if recall5_scores else 0.0,
        "recall_at_10": round(statistics.mean(recall10_scores), 4) if recall10_scores else 0.0,
        "mrr": round(statistics.mean(mrr_scores), 4) if mrr_scores else 0.0,
        "evidence_hit_rate": round(statistics.mean(evidence_hits), 4) if evidence_hits else 0.0,
        "stale_fact_leakage_rate": round(statistics.mean(stale_leaks), 4) if stale_leaks else 0.0,
        "historical_lineage_coverage": round(statistics.mean(lineage_hits), 4) if lineage_hits else 0.0,
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "per_query": per_query,
    }


def main() -> None:
    meetings = _load_jsonl(DATASET_DIR / "meetings.jsonl")
    queries = _load_jsonl(DATASET_DIR / "queries.jsonl")

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()

    clear_incognito_vectors(SESSION_ID)
    try:
        _ingest_benchmark_corpus(db, meetings, SESSION_ID)
        summary = {}
        for mode in MODES:
            summary[mode] = evaluate_mode(db, queries, mode, SESSION_ID)
    finally:
        clear_incognito_vectors(SESSION_ID)
        db.close()
        engine.dispose()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 1B Baseline Comparison (v1.0-frozen, RAM-only) ===")
    print(
        f"{'Mode':<10} | {'R@5':>6} | {'R@10':>6} | {'MRR':>6} | "
        f"{'EvHit':>6} | {'Stale%':>7} | {'Lineage':>7} | {'p50ms':>7} | {'p95ms':>7}"
    )
    print("-" * 82)
    for mode in MODES:
        s = summary[mode]
        print(
            f"{mode:<10} | {s['recall_at_5']:>6.3f} | {s['recall_at_10']:>6.3f} | {s['mrr']:>6.3f} | "
            f"{s['evidence_hit_rate']:>6.3f} | {s['stale_fact_leakage_rate']:>6.1%} | "
            f"{s['historical_lineage_coverage']:>7.3f} | {s['latency_p50_ms']:>7.1f} | {s['latency_p95_ms']:>7.1f}"
        )
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
