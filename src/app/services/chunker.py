"""Speaker-turn-aware transcript chunker with verbatim character span offsets.

Reuses ``clean_transcript`` and ``parse_utterances`` so chunk boundaries always
align with complete speaker utterances and never split mid-turn.
"""

from typing import Optional

from app.services.structured_extractor import parse_utterances
from app.services.transcript_processor import clean_transcript


def _locate_span(
    raw_transcript: str,
    evidence: str,
    search_from: int,
) -> tuple[Optional[int], Optional[int], int]:
    """Locate ``evidence`` inside ``raw_transcript`` starting at ``search_from``.

    Returns ``(start_char, end_char, next_search_from)``.
    """
    if not evidence:
        return None, None, search_from
    idx = raw_transcript.find(evidence, search_from)
    if idx != -1:
        return idx, idx + len(evidence), idx + len(evidence)
    # Fallback search in case cleaning reordered blank lines
    idx = raw_transcript.find(evidence)
    if idx != -1:
        return idx, idx + len(evidence), search_from
    return None, None, search_from


def chunk_meeting_transcript(
    meeting_id: int,
    raw_transcript: str,
    max_turns: int = 1,
    max_chars: int = 1200,
    source_type: str = "meeting",
) -> list[dict]:
    """Split a meeting transcript into speaker-turn-aware chunks.

    Each returned dict contains:
        - ``chunk_id``: stable ID scoped to ``meeting_id``
        - ``meeting_id``: owning meeting identifier
        - ``source_type``: ``"meeting"`` (extensible for Phase 2B artifacts)
        - ``speaker``: speaker label (comma-joined if multiple turns grouped)
        - ``start_char`` / ``end_char``: offsets into ``raw_transcript`` (or ``None``)
        - ``text``: verbatim utterance line(s), never split mid-utterance
    """
    if not raw_transcript or not raw_transcript.strip():
        return []

    clean_text = clean_transcript(raw_transcript)
    utterances = parse_utterances(clean_text)
    if not utterances:
        return []

    # Attach exact character offsets into the original transcript
    enriched: list[dict] = []
    cursor = 0
    for utt in utterances:
        evidence = utt.get("evidence") or utt.get("text") or ""
        start, end, cursor = _locate_span(raw_transcript, evidence, cursor)
        enriched.append({
            "speaker": utt.get("speaker") or "Unknown",
            "text": evidence,
            "start_char": start,
            "end_char": end,
        })

    # Group utterances without ever splitting mid-utterance
    chunks: list[dict] = []
    bucket: list[dict] = []
    bucket_len = 0

    def _flush() -> None:
        if not bucket:
            return
        speakers_seen: list[str] = []
        for item in bucket:
            spk = item["speaker"]
            if spk not in speakers_seen:
                speakers_seen.append(spk)
        starts = [item["start_char"] for item in bucket if item["start_char"] is not None]
        ends = [item["end_char"] for item in bucket if item["end_char"] is not None]
        chunks.append({
            "chunk_id": f"m{meeting_id}_c{len(chunks)}",
            "meeting_id": meeting_id,
            "source_type": source_type,
            "speaker": ", ".join(speakers_seen),
            "start_char": min(starts) if starts else None,
            "end_char": max(ends) if ends else None,
            "text": "\n".join(item["text"] for item in bucket),
        })

    for item in enriched:
        item_len = len(item["text"])
        if bucket and (len(bucket) >= max_turns or bucket_len + item_len + 1 > max_chars):
            _flush()
            bucket = []
            bucket_len = 0
        bucket.append(item)
        bucket_len += item_len + (1 if len(bucket) > 1 else 0)

    _flush()
    return chunks
