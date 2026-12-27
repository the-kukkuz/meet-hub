"""Integrity checks for the frozen multi-meeting benchmark dataset (v1.0-frozen)."""

import hashlib
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "eval" / "dataset"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_manifest_checksums_match():
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "v1.0-frozen"
    for filename, expected_hash in manifest["checksums"].items():
        actual_hash = _sha256(DATASET_DIR / filename)
        assert actual_hash == expected_hash, f"Checksum mismatch for {filename}"


def test_benchmark_meetings_and_queries_schema():
    meetings = _load_jsonl(DATASET_DIR / "meetings.jsonl")
    queries = _load_jsonl(DATASET_DIR / "queries.jsonl")

    assert len(meetings) == 8
    assert len(queries) == 24

    meeting_map = {m["meeting_id"]: m for m in meetings}
    assert set(meeting_map.keys()) == set(range(1, 9))

    categories: dict[str, int] = {}
    for q in queries:
        categories[q["category"]] = categories.get(q["category"], 0) + 1
        assert q["temporal_intent"] in {"static", "current", "historical", "negative"}
        for mid in q["gold_meeting_ids"]:
            assert mid in meeting_map
        for mid in q["stale_meeting_ids"]:
            assert mid in meeting_map

        # Every gold evidence snippet must exist verbatim inside one of the gold meetings
        gold_corpus = "\n".join(meeting_map[mid]["transcript"] for mid in q["gold_meeting_ids"])
        for snippet in q["gold_evidence_snippets"]:
            assert snippet in gold_corpus, (
                f"{q['query_id']}: snippet not found verbatim in gold meetings: {snippet!r}"
            )

    assert categories == {
        "semantic_paraphrase": 5,
        "multi_hop_ownership_blocker": 5,
        "current_state_temporal": 5,
        "historical_audit_drift": 5,
        "negative_guardrail": 4,
    }
