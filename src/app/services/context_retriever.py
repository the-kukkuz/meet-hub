import json
import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Meeting, CalendarEvent
from app.services.knowledge_service import (
    get_knowledge_facts_for_query
)


STOP_WORDS = {
    "what", "who", "when", "where", "why",
    "how", "the", "is", "are", "was", "were",
    "and", "for", "from", "with", "has",
    "have", "been", "about", "tell", "me",
    "all", "show", "give", "which"
}


def get_keywords(query: str) -> set[str]:

    return {
        word for word in re.findall(r"\w+", query.lower())
        if word not in STOP_WORDS and len(word) > 2
    }


def retrieve_context(
    db: Session,
    query: str,
    limit: int = 10
) -> list[dict]:

    keywords = get_keywords(query)
    records = []

    # 1. Retrieve stored meetings
    meetings = db.scalars(
        select(Meeting).order_by(Meeting.date.desc())
    ).all()

    for meeting in meetings:

        record = {
            "type": "meeting",
            "meeting_id": meeting.id,
            "title": meeting.title,
            "date": str(meeting.date),
            "speakers": meeting.speakers,
            "transcript": meeting.transcript,
            "processed_data": meeting.processed_data
        }

        records.append(record)

    # 2. Retrieve calendar events
    events = db.scalars(
        select(CalendarEvent).order_by(
            CalendarEvent.created_at.desc()
        )
    ).all()

    for event in events:

        record = {
            "type": "calendar_event",
            "meeting_id": event.source_meeting_id,
            "title": event.title,
            "description": event.description,
            "owner": event.owner,
            "deadline": event.date,
            "priority": event.priority,
            "status": event.status,
            "resolution_reason": event.resolution_reason
        }

        records.append(record)

    # 3. Retrieve knowledge graph facts
    facts = get_knowledge_facts_for_query(db, query)

    for fact in facts:

        records.append({
            "type": "knowledge_graph",
            **fact
        })

    # 4. Rank records by relevance
    ranked = []

    for record in records:

        text = json.dumps(record, default=str).lower()

        score = sum(
            word in text for word in keywords
        )

        if score > 0:
            ranked.append((score, record))

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if ranked:
        return [record for _, record in ranked[:limit]]

    # Fallback for broad or unmatched questions
    return records[:limit]