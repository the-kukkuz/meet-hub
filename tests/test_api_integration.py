"""Integration tests for all backend routes and API contracts."""

import json
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.database import get_db, Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

@pytest.fixture
def client():
    """Create test client with fresh in-memory SQLite database."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_and_root(client):
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "healthy"}

    r_root = client.get("/")
    assert r_root.status_code == 200


def test_transcripts_processing_pipeline(client):
    transcript = "Alice: We will launch the new UI on Friday.\nBob: I will update docs."
    
    # Process
    r_proc = client.post("/transcripts/process", json={"transcript": transcript})
    assert r_proc.status_code == 200
    pdata = r_proc.json()
    assert "clean_text" in pdata
    assert pdata["metadata"]["word_count"] > 0

    # Extract
    r_ext = client.post("/transcripts/extract", json={"transcript": transcript})
    assert r_ext.status_code == 200
    edata = r_ext.json()
    assert "decisions" in edata
    assert "action_items" in edata

    # Sentiment
    r_sent = client.post("/meetings/sentiment", json={"transcript": pdata["clean_text"]})
    assert r_sent.status_code == 200
    sdata = r_sent.json()
    assert "timeline" in sdata

    # Summary with deadlines
    r_sum = client.post("/meetings/summary", json={
        "decisions": edata["decisions"],
        "action_items": edata["action_items"],
        "sentiment_timeline": sdata["timeline"],
        "speaker_summary": sdata["speaker_summary"]
    })
    assert r_sum.status_code == 200
    assert "summary" in r_sum.json()


def test_meetings_and_calendar_lifecycle(client):
    # Save meeting
    meeting_payload = {
        "title": "Release Sprint",
        "word_count": 25,
        "speakers": ["Alice", "Bob"],
        "transcript": "Alice: Bob will finish testing by 2026-11-01.",
        "processed_data": {
            "decisions": [{"text": "Ship on Monday", "priority": "HIGH", "confidence": 0.9}],
            "action_items": [
                {"task": "Finish testing", "owner": "Bob", "deadline": "2026-11-01", "priority": "HIGH"}
            ]
        }
    }
    r_save = client.post("/meetings", json=meeting_payload)
    assert r_save.status_code == 201
    save_resp = r_save.json()
    meeting_id = save_resp["meeting"]["id"]

    # Get single meeting
    r_get = client.get(f"/meetings/{meeting_id}")
    assert r_get.status_code == 200
    assert r_get.json()["title"] == "Release Sprint"

    # List meetings
    r_list = client.get("/meetings")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1

    # Verify calendar auto-assignment
    r_cal = client.get("/calendar")
    assert r_cal.status_code == 200
    cal_events = r_cal.json()
    assert len(cal_events) == 1
    event_id = cal_events[0]["id"]
    assert cal_events[0]["title"] == "Finish testing"
    assert cal_events[0]["owner"] == "Bob"
    assert cal_events[0]["status"] == "ACTIVE"

    # Resolve event
    r_res = client.patch(f"/calendar/{event_id}/resolve", json={"reason": "Testing complete"})
    assert r_res.status_code == 200
    assert r_res.json()["status"] == "RESOLVED"

    # Resolve event without body
    r_res2 = client.patch(f"/calendar/{event_id}/resolve")
    assert r_res2.status_code == 200

    # Delete calendar event
    r_del_cal = client.delete(f"/calendar/{event_id}")
    assert r_del_cal.status_code == 200

    # Delete meeting
    r_del = client.delete(f"/meetings/{meeting_id}")
    assert r_del.status_code == 200

    # Verify not found
    r_get404 = client.get(f"/meetings/{meeting_id}")
    assert r_get404.status_code == 404


def test_calendar_sync(client):
    # Save a meeting directly
    meeting_payload = {
        "title": "Strategy Sync",
        "word_count": 10,
        "speakers": ["Dana"],
        "transcript": "Dana: I will deploy the server.",
        "processed_data": {
            "decisions": [],
            "action_items": [
                {"what": "Deploy the server", "who": "Dana", "when": "Friday", "priority": "medium"}
            ]
        }
    }
    client.post("/meetings", json=meeting_payload)

    # Sync calendar
    r_sync = client.post("/calendar/sync")
    assert r_sync.status_code == 200
    data = r_sync.json()
    assert "synced_meetings" in data


def test_cross_meeting_analyzer_iso_dates(client):
    meetings_data = [
        {
            "meeting_id": 1,
            "title": "Meeting A",
            "date": "2026-10-15T10:00:00",
            "decisions": [{"text": "Launch mobile app"}],
            "action_items": [{"owner": "Alice", "task": "Design UI"}]
        },
        {
            "meeting_id": 2,
            "title": "Meeting B",
            "date": "2026-10-25T14:30:00",
            "decisions": [{"text": "Delay mobile app"}],
            "action_items": [{"owner": "Bob", "task": "QA tests"}]
        }
    ]
    r = client.post("/meetings/cross-analyze", json={
        "query": "What is happening with the mobile app?",
        "meetings": meetings_data
    })
    assert r.status_code == 200
    res = r.json()
    assert "answer" in res
    assert "cross_meeting_insights" in res
    assert "conflicting_decisions" in res
    assert len(res["conflicting_decisions"]) >= 1


def test_meetings_query_fallback_when_groq_returns_empty(client, monkeypatch):
    monkeypatch.setattr("app.main.generate_answer", lambda q, ctx: "")

    meeting_payload = {
        "title": "Fallback Test Sync",
        "word_count": 12,
        "speakers": ["Alice", "Bob"],
        "transcript": "Alice: Bob will ship the billing patch on Friday.",
        "processed_data": {"decisions": [], "action_items": []},
    }
    client.post("/meetings", json=meeting_payload)

    r = client.post("/meetings/query", json={
        "query": "Who will ship the billing patch?",
        "context": ["Alice: Bob will ship the billing patch on Friday."],
    })
    assert r.status_code == 200
    data = r.json()
    assert data["answer"].startswith("[Rule-based fallback]")
    assert "Bob" in data["answer"]


def test_knowledge_query_fallback_when_groq_returns_empty(client, monkeypatch):
    monkeypatch.setattr("app.main.generate_answer", lambda q, ctx: "")

    meeting_payload = {
        "title": "Knowledge Fallback Sync",
        "word_count": 15,
        "speakers": ["Priya"],
        "transcript": "Meeting: Knowledge Fallback Sync\nPriya: I will migrate the staging database.",
        "processed_data": {"decisions": [], "action_items": []},
    }
    m_id = client.post("/meetings", json=meeting_payload).json()["meeting"]["id"]

    r = client.post("/knowledge/query", json={
        "question": "Who will migrate the staging database?",
        "meeting_id": m_id,
    })
    assert r.status_code == 200
    data = r.json()
    assert "Priya" in data["answer"]
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) >= 1


def test_delete_meeting_cleans_up_knowledge_graph_preserving_shared_entities(client):
    m1 = client.post("/meetings", json={
        "title": "Meeting Alpha",
        "word_count": 10,
        "speakers": ["Alice"],
        "transcript": "Meeting: Meeting Alpha\nAlice: We decided to adopt Redis caching.",
        "processed_data": {"decisions": [], "action_items": []},
    }).json()["meeting"]["id"]

    m2 = client.post("/meetings", json={
        "title": "Meeting Beta",
        "word_count": 10,
        "speakers": ["Alice"],
        "transcript": "Meeting: Meeting Beta\nAlice: We decided to benchmark latency.",
        "processed_data": {"decisions": [], "action_items": []},
    }).json()["meeting"]["id"]

    r_del = client.delete(f"/meetings/{m1}")
    assert r_del.status_code == 200
    assert r_del.json()["knowledge_deleted"]["deleted_relationships"] >= 1
    assert r_del.json()["knowledge_deleted"]["deleted_entities"] >= 1

    entities = client.get("/knowledge/entities").json()
    names = {e["name"] for e in entities}
    assert "Meeting Alpha" not in names
    assert "Meeting Beta" in names
    assert "Alice" in names


def test_header_labels_excluded_from_speakers_and_sentiment(client):
    transcript = (
        "Meeting: Q4 Mobile Beta Follow-up\n"
        "Date: 2026-10-19\n"
        "Alice: Let's delay the mobile beta launch.\n"
        "Bob: I already finished the SSL certificates.\n"
    )
    proc = client.post("/transcripts/process", json={"transcript": transcript}).json()
    assert proc["metadata"]["speakers"] == ["Alice", "Bob"]
    assert any("delay" in d["decision"].lower() for d in proc["decisions"])

    sent = client.post("/meetings/sentiment", json={"transcript": proc["clean_text"]}).json()
    sent_speakers = [s["speaker"] for s in sent["speaker_summary"]]
    assert "Meeting" not in sent_speakers
    assert "Date" not in sent_speakers
    assert sent_speakers == ["Alice", "Bob"]


def test_incognito_session_is_isolated_and_clearable(client):
    from app.database import get_db

    # Remove the in-memory fixture override temporarily so get_db routing executes
    saved_override = app.dependency_overrides.pop(get_db, None)
    try:
        headers_a = {"X-Incognito-Session": "incog-test-session-aaa111"}
        headers_b = {"X-Incognito-Session": "incog-test-session-bbb222"}

        # Save a meeting in session A
        r_save = client.post(
            "/meetings",
            headers=headers_a,
            json={
                "title": "Secret Temp Sync",
                "word_count": 10,
                "speakers": ["Alice"],
                "transcript": "Alice: We decided to test incognito mode.",
                "processed_data": {"decisions": [], "action_items": []},
            },
        )
        assert r_save.status_code == 201

        # Visible in session A, invisible in session B
        list_a = client.get("/meetings", headers=headers_a).json()
        list_b = client.get("/meetings", headers=headers_b).json()
        assert len(list_a) == 1
        assert list_a[0]["title"] == "Secret Temp Sync"
        assert len(list_b) == 0

        # Clearing session A disposes it
        r_clear = client.delete("/session/incognito", headers=headers_a)
        assert r_clear.status_code == 200
        assert r_clear.json()["cleared"] is True

        # Session A is now empty again
        list_a_after = client.get("/meetings", headers=headers_a).json()
        assert len(list_a_after) == 0

        # Clean up session B too
        client.delete("/session/incognito", headers=headers_b)
    finally:
        if saved_override is not None:
            app.dependency_overrides[get_db] = saved_override
